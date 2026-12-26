"""Paired request comparisons and trace reduction."""
from dataclasses import asdict
import json
from .engine import Config, POLICIES, Request, simulate


def burst(count=40):
    def warm(i, arrival):
        return Request(f"warm-{i:02}", arrival, tuple(range(256)) + (500 + i,), 12)
    return [warm(0, 0), warm(1, 0),
            Request("cold-search", 1, tuple(range(900, 1157)), 12),
            *(warm(i + 2, 2 + i * 2) for i in range(count))]


def load_trace(path):
    result = []
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                d = json.loads(line)
                if (not isinstance(d, dict) or set(d) != {"id", "arrival_ms", "tokens", "output"}
                        or not isinstance(d["tokens"], list)):
                    raise ValueError("expected id, arrival_ms, tokens (array), output")
                result.append(Request(d["id"], d["arrival_ms"], tuple(d["tokens"]), d["output"]))
            except ValueError as exc:
                raise ValueError(f"line {i}: {exc}") from exc
    return result


def compare(trace, cfg, name):
    return dict(workload=name, config=asdict(cfg),
                runs=[simulate(trace, cfg, p) for p in POLICIES])


def delays(baseline, candidate):
    base = {r["id"]: r for r in baseline["requests"]}
    return {r["id"]: r["first_ms"] - base[r["id"]]["first_ms"]
            for r in candidate["requests"]}


def reduce_trace(trace, cfg, policy, victim, threshold, limit=250):
    """Preserve the original victim. Finish with a deletion sweep unless capped."""
    current = list(trace)
    attempts = 0
    parts = 2
    while len(current) > 1:
        chunk = (len(current) + parts - 1) // parts
        for start in range(0, len(current), chunk):
            trial = current[:start] + current[start + chunk:]
            if not any(r.id == victim for r in trial):
                continue
            if attempts >= limit:
                return current, attempts, False
            attempts += 1
            a = simulate(trial, cfg, "fifo")
            b = simulate(trial, cfg, policy)
            if delays(a, b)[victim] > threshold:
                current = trial
                parts = max(2, parts - 1)
                break
        else:
            if chunk == 1:
                break
            parts = min(len(current), parts * 2)
    return current, attempts, True
