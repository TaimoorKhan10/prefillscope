"""Select among measured burst configurations. No extrapolation or server changes."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from .bench import CPU, write_private
from .schema import ROW_FIELDS, check_run


@dataclass(frozen=True)
class Limits:
    min_runs: int = 3
    min_successes: int = 20
    max_p95_ms: float | None = None
    max_p95_tpot_ms: float | None = None
    max_error_rate: float = 0
    max_gpu_mib: float | None = None
    usd_per_hour: float | None = None

    def __post_init__(self):
        _integer(self.min_runs, 1, 128)
        _integer(self.min_successes, 1, 1000)
        _number(self.max_error_rate, 1)
        for value in (self.max_p95_ms, self.max_p95_tpot_ms, self.max_gpu_mib,
                      self.usd_per_hour):
            if value is not None:
                _number(value, 1e12)


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"expected integer in [{low}, {high}]")


def _number(value, high):
    if type(value) not in (float, int) or not 0 <= value <= high:
        raise ValueError(f"expected finite number in [0, {high}]")


def _p95(values):
    return sorted(values)[(95 * len(values) - 1) // 100] if values else None


def _trial(run):
    rows = run["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 1000:
        raise ValueError("expected 1–1000 requests per run")
    check_run(run)
    _integer(run["schema"], 1, 1)
    _integer(run["warmup"], 0, 10)
    _integer(run["concurrency"], 1, 32)
    _integer(run["max_tokens"], 1, 4096)
    _integer(run["gpu_samples"], 0, 10**9)
    _integer(run["errors"], 0, len(rows))
    if (run["peak_gpu_mib"] is None) != (run["gpu_samples"] == 0):
        raise ValueError("inconsistent GPU samples")
    if run["peak_gpu_mib"] is not None:
        _integer(run["peak_gpu_mib"], 0, 10**9)
    variant = run.get("variant", "default")
    if (not re.fullmatch(r"[A-Za-z0-9_.-]{1,48}", variant)
            or not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,160}", run["model"])
            or not re.fullmatch("[0-9a-f]{64}", run["workload"])):
        raise ValueError("invalid variant, model or workload fingerprint")
    context = {k: run[k] for k in ("workload", "model", "max_tokens", "warmup",
                                   "architecture", "python")}
    for key in ("architecture", "python"):
        if not re.fullmatch(r"[a-zA-Z0-9_.+-]{1,80}", context[key]):
            raise ValueError("invalid runtime metadata")
    timeout = run.get("timeout_s")
    if timeout is not None:
        _number(timeout, 600)
        if not timeout or run["engine"] in CPU:
            raise ValueError("unexpected timeout")
        timeout = float(timeout)
    context.update(timeout_s=timeout, requests=len(rows),
                   backend="reference" if run["engine"] in CPU else "server")
    elapsed = run["elapsed_ms"]
    if run["concurrency"] > len(rows):
        raise ValueError("concurrency exceeds request count")
    if elapsed < 1e-6:
        raise ValueError("invalid elapsed time")
    first, tpot, counts, measurements = [], [], [], []
    for i, row in enumerate(rows):
        queue, latency = row["queue_ms"], row["latency_ms"]
        if row["id"] != f"r{i:04}" or queue + (latency or 0) > elapsed + 1e-6:
            raise ValueError("unexpected request ID, order or timing")
        measurements.append([(float(row[k]) or 0.0) if k.endswith("_ms") and row[k] is not None
                             else row[k] for k in ROW_FIELDS])
        count = row["output_tokens"]
        if row["status"] == "error":
            if any(row[k] is not None for k in ("ttft_ms", "latency_ms", "output_tokens")):
                raise ValueError("failed request contains success data")
            continue
        if count is not None:
            _integer(count, 0, run["max_tokens"])
        first.append(queue + row["ttft_ms"])
        counts.append(count)
        if count and count > 1:
            tpot.append((latency - row["ttft_ms"]) / (count - 1))
    if run["errors"] != len(rows) - len(first):
        raise ValueError("inconsistent error count")
    # Ignore labels and derived summaries when detecting copied observations.
    data = json.dumps([float(elapsed), measurements], separators=(",", ":"))
    tokens = sum(counts) if counts and all(counts) else None
    trial = dict(digest=sha256(data.encode()).hexdigest(), successes=len(first),
                 error_rate=run["errors"] / len(rows), elapsed_ms=elapsed,
                 output_tokens=tokens, tps=tokens * 1000 / elapsed if tokens else None,
                 p95_ms=_p95(first), p95_tpot_ms=_p95(tpot) if len(tpot) == len(first) else None,
                 peak_gpu_mib=run["peak_gpu_mib"], gpu_samples=run["gpu_samples"])
    return context, (run["engine"], variant, run["concurrency"]), trial


def _candidate(key, trials, limits):
    engine, variant, concurrency = key
    trials.sort(key=lambda t: t["digest"])
    reasons = []
    if len(trials) < limits.min_runs:
        reasons.append("too few runs")
    checks = (("p95_ms", limits.max_p95_ms), ("p95_tpot_ms", limits.max_p95_tpot_ms),
              ("error_rate", limits.max_error_rate), ("peak_gpu_mib", limits.max_gpu_mib))
    for i, t in enumerate(trials, 1):
        if t["successes"] < limits.min_successes:
            reasons.append(f"run {i}: too few successful requests")
        if t["tps"] is None:
            reasons.append(f"run {i}: missing positive token counts")
        for metric, cap in checks:
            if cap is not None:
                if t[metric] is None:
                    reasons.append(f"run {i}: missing {metric}")
                elif t[metric] > cap:
                    reasons.append(f"run {i}: {metric} exceeds budget")
    rates = [t["tps"] for t in trials]
    tails = [t["p95_ms"] for t in trials]
    result = dict(id=f"{engine}/{variant}/c{concurrency}", engine=engine, variant=variant,
                  concurrency=concurrency, reasons=reasons, runs=trials,
                  worst_p95_ms=max(tails) if None not in tails else None,
                  median_tps=None, min_tps=None, max_tps=None)
    if None not in rates:
        result.update(median_tps=median(rates), min_tps=min(rates), max_tps=max(rates))
    if limits.usd_per_hour is not None:
        cost = limits.usd_per_hour * sum(t["elapsed_ms"] for t in trials) / 3_600_000
        successes = sum(t["successes"] for t in trials)
        result.update(usd_per_success=cost / successes if successes else None,
                      usd_per_million_tokens=cost * 1e6 / sum(t["output_tokens"] for t in trials)
                      if None not in rates else None)
    return result


def optimize(runs, limits=Limits()):
    groups = defaultdict(list)
    seen = set()
    context = None
    for run in runs:
        if len(seen) >= 128:
            raise ValueError("at most 128 runs")
        try:
            current, key, trial = _trial(run)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("expected PrefillScope schema 1 benchmark") from exc
        if context is not None and current != context:
            raise ValueError("incomparable workload, model, warmup, deadline or runtime")
        context = current
        if trial["digest"] in seen:
            raise ValueError("duplicate measurement")
        seen.add(trial["digest"])
        groups[key].append(trial)
    if not groups:
        raise ValueError("no benchmark data")
    candidates = [_candidate(k, groups[k], limits) for k in sorted(groups)]
    feasible = sorted((c for c in candidates if not c["reasons"]),
                      key=lambda c: (-c["median_tps"], c["worst_p95_ms"],
                                     c["concurrency"], c["id"]))

    def dominates(a, b):
        return (a["median_tps"] >= b["median_tps"] and a["worst_p95_ms"] <= b["worst_p95_ms"]
                and (a["median_tps"] > b["median_tps"] or a["worst_p95_ms"] < b["worst_p95_ms"]))

    return dict(schema="prefillscope.optimization.v1", context=context, limits=asdict(limits),
                recommendation=feasible[0]["id"] if feasible else None,
                pareto=[b["id"] for b in feasible if not any(dominates(a, b) for a in feasible)],
                candidates=candidates)


def configure(sub):
    p = sub.add_parser("optimize", help="rank measured configurations under burst budgets")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--min-runs", type=int, default=3)
    p.add_argument("--min-successes", type=int, default=20, help="per run")
    p.add_argument("--max-p95-ms", type=float, help="TTFT including client queue")
    p.add_argument("--max-p95-tpot-ms", type=float, help="p95 of per-request decode proxies")
    p.add_argument("--max-error-rate", type=float, default=0, help="fraction from 0 to 1")
    p.add_argument("--max-gpu-mib", type=float, help="sampled aggregate device usage")
    p.add_argument("--usd-per-hour", type=float, help="constant total deployment price")
    p.add_argument("--html", type=Path)


def _unique(items):
    record = dict(items)
    if len(items) != len(record):
        raise ValueError("duplicate JSON field")
    return record


def _read(paths):
    if len(paths) > 128:
        raise ValueError("at most 128 runs")
    for path in paths:
        if not path.is_file():
            raise ValueError("expected regular benchmark files")
        with path.open("rb") as f:
            data = f.read(1024**2 + 1)
        if len(data) > 1024**2:
            raise ValueError("optimizer input exceeds 1 MiB per run")
        yield json.loads(data, object_pairs_hook=_unique)


def execute(args):
    limits = Limits(**{k: vars(args)[k] for k in asdict(Limits())})
    report = optimize(_read(args.runs), limits)
    if args.html:
        from .frontier import render
        write_private(args.html, render(report))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["recommendation"] is None)
