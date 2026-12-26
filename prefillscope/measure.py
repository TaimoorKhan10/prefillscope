"""Pair first-token measurements from independent benchmark runs by request ID."""
import json
import math


def read_measurements(path):
    values = {}
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"id", "ttft_ms"}:
                raise ValueError(f"line {i}: expected id and ttft_ms")
            name, value = row["id"], row["ttft_ms"]
            if not isinstance(name, str) or not name.strip() or name in values:
                raise ValueError(f"line {i}: missing or duplicate request ID")
            if value is not None and (type(value) not in (float, int) or
                                      not 0 <= value < math.inf):
                raise ValueError(f"line {i}: invalid ttft_ms")
            values[name] = value
    if not values:
        raise ValueError("empty benchmark")
    return values


def measured(base, candidate, threshold):
    extra = set(candidate) - set(base)
    if extra:
        raise ValueError("candidate includes IDs outside baseline")
    if any(v is None for v in base.values()):
        raise ValueError("baseline must have a first-token time for every request")
    missed = [k for k in base if candidate.get(k) is None]
    deltas = {k: candidate[k] - v for k, v in base.items() if candidate.get(k) is not None}
    failed = sorted((k for k in deltas if deltas[k] > threshold),
                    key=deltas.get, reverse=True)

    def p95(values):
        return sorted(values)[math.ceil(.95 * len(values)) - 1]

    return dict(total=len(base), missing_or_timed_out=missed,
                baseline_p95_ms=p95(base.values()),
                candidate_p95_ms=None if missed else p95(candidate.values()),
                regressions=[dict(id=k, extra_ms=deltas[k]) for k in failed],
                passed=not missed and not failed)
