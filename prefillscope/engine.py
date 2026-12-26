"""Deterministic, decode-first, continuous batching with a bounded prefix cache."""
from dataclasses import asdict, dataclass
import math

POLICIES = ("fifo", "prefix", "fair")


@dataclass(frozen=True)
class Config:
    blocks: int = 64
    block_size: int = 16
    batch: int = 2
    budget: int = 64
    prefill_us: float = 20
    decode_us: float = 250
    step_us: float = 100
    age_ms: float = 20

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name in ("blocks", "block_size", "batch", "budget"):
                if type(value) is not int or not 1 <= value <= 1000000:
                    raise ValueError(f"invalid {name}")
            elif type(value) not in (float, int) or not 0 <= value <= 1e9:
                raise ValueError(f"invalid {name}")
        if self.budget < self.batch or min(self.prefill_us, self.decode_us) < 0.001:
            raise ValueError("budget must cover batch and token costs must be positive")


@dataclass(frozen=True)
class Request:
    id: str
    arrival_ms: float
    tokens: tuple
    output: int

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip() or len(self.id) > 128:
            raise ValueError("expected nonempty id of at most 128 characters")
        if type(self.arrival_ms) not in (int, float) or not 0 <= self.arrival_ms <= 1e9:
            raise ValueError("invalid arrival_ms")
        if not isinstance(self.tokens, tuple) or not 1 <= len(self.tokens) <= 131072:
            raise ValueError("expected 1–131072 prompt token IDs")
        if any(type(t) is not int or t < 0 for t in self.tokens):
            raise ValueError("expected nonnegative integer token IDs")
        if type(self.output) is not int or not 1 <= self.output <= 131072:
            raise ValueError("expected 1–131072 output tokens")


class Cache:
    """Intern blocks by (parent node, token tuple). Evict idle leaves only."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.edges = {}
        self.nodes = {}  # node -> [edge, child count, pins, last touch]
        self.clock = self.private = self.peak = self.evictions = 0

    def path(self, tokens, create=False):
        size = self.cfg.block_size
        parent = 0
        result = []
        for pos in range(0, len(tokens) - size + 1, size):
            edge = (parent, tokens[pos:pos + size])
            if edge not in self.edges:
                if not create:
                    break
                self.clock += 1
                self.edges[edge] = self.clock
                self.nodes[self.clock] = [edge, 0, 0, self.clock]
                if parent:
                    self.nodes[parent][1] += 1
            parent = self.edges[edge]
            result.append(parent)
        return result

    def touch(self, path, change):
        for key in path:
            self.clock += 1
            self.nodes[key][2] += change
            self.nodes[key][3] = self.clock

    def reserve(self, req):
        size = self.cfg.block_size
        # Keep the final prompt token for logits, even on an exact match.
        path = self.path(req.tokens[:-1])
        need = math.ceil((len(req.tokens) + req.output - 1) / size) - len(path)
        # A failed reservation must leave residency and recency unchanged.
        extra_pins = sum(not self.nodes[k][2] for k in path)
        busy = sum(bool(v[2]) for v in self.nodes.values())
        if self.private + need + busy + extra_pins > self.cfg.blocks:
            return None
        self.touch(path, 1)
        while len(self.nodes) + self.private + need > self.cfg.blocks:
            idle = [(v[3], k) for k, v in self.nodes.items() if not v[1] and not v[2]]
            assert idle
            _, victim = min(idle)
            edge = self.nodes.pop(victim)[0]
            del self.edges[edge]
            if edge[0]:
                self.nodes[edge[0]][1] -= 1
            self.evictions += 1
        self.private += need
        self.peak = max(self.peak, len(self.nodes) + self.private)
        return path, need

    def release(self, req, path, need):
        self.private -= need
        self.touch(path, -1)
        self.touch(self.path(req.tokens, create=True), 0)
        assert len(self.nodes) + self.private <= self.cfg.blocks


@dataclass
class Running:
    request: Request
    path: list
    reserved: int
    remaining: int
    output: int
    row: dict


def simulate(trace, cfg, policy):
    if policy not in POLICIES or not trace or len({r.id for r in trace}) != len(trace):
        raise ValueError("expected a known policy and nonempty workload with unique IDs")
    order = sorted(trace, key=lambda r: r.arrival_ms)
    for r in order:
        if len(r.tokens) + r.output - 1 > cfg.blocks * cfg.block_size:
            raise ValueError(f"{r.id}: cannot fit in the configured KV capacity")
    cache = Cache(cfg)
    active, waiting, rows = [], [], {}
    cursor = 0
    now = order[0].arrival_ms * 1000
    while cursor < len(order) or waiting or active:
        if not active and not waiting:
            now = max(now, order[cursor].arrival_ms * 1000)
        while cursor < len(order) and order[cursor].arrival_ms * 1000 <= now:
            waiting.append(order[cursor])
            cursor += 1
        while waiting and len(active) < cfg.batch:
            chosen = 0
            if policy == "prefix" or (policy == "fair" and
                                      now < (waiting[0].arrival_ms + cfg.age_ms) * 1000):
                chosen = max(range(len(waiting)),
                             key=lambda i: len(cache.path(waiting[i].tokens[:-1])))
            r = waiting[chosen]
            held = cache.reserve(r)
            if held is None:
                break
            waiting.pop(chosen)
            path, need = held
            cached = len(path) * cfg.block_size
            row = dict(id=r.id, arrival_ms=r.arrival_ms, start_ms=now / 1000,
                       prompt=len(r.tokens), output=r.output, cached=cached,
                       overtakes=sum(p["arrival_ms"] > r.arrival_ms and p["start_ms"] < now / 1000
                                     for p in rows.values()))
            rows[r.id] = row
            active.append(Running(r, path, need, len(r.tokens) - cached, r.output, row))
        assert active
        decoders = [a for a in active if not a.remaining]
        budget = cfg.budget - len(decoders)
        first = []
        for a in active:
            if a.remaining and budget:
                take = min(a.remaining, budget)
                a.remaining -= take
                budget -= take
                if not a.remaining:
                    first.append(a)
        prefill = cfg.budget - budget - len(decoders)
        now += cfg.step_us + prefill * cfg.prefill_us + len(decoders) * cfg.decode_us
        for a in first:
            a.row["first_ms"] = now / 1000
        for a in first + decoders:
            a.output -= 1
            if a.output == 0:
                a.row["end_ms"] = now / 1000
                cache.release(a.request, a.path, a.reserved)
                active.remove(a)
    records = [rows[r.id] for r in order]

    def percentile(key):
        values = sorted(row[key] - row["arrival_ms"] for row in records)
        return values[math.ceil(0.95 * len(values)) - 1]

    elapsed = now - order[0].arrival_ms * 1000
    metrics = dict(requests=len(records), p95_ttft_ms=percentile("first_ms"),
                   p95_latency_ms=percentile("end_ms"),
                   max_wait_ms=max(r["start_ms"] - r["arrival_ms"] for r in records),
                   max_overtakes=max(r["overtakes"] for r in records),
                   hit_pct=100 * sum(r["cached"] for r in records) / sum(len(r.tokens) for r in order),
                   throughput_tps=1e6 * sum(r.output for r in order) / elapsed,
                   peak_blocks=cache.peak, evictions=cache.evictions)
    return dict(policy=policy, metrics=metrics, requests=records)
