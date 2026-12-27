import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

from . import bench, optimize
from .audit import burst, compare, delays, load_trace, reduce_trace
from .engine import Config
from .measure import measured, read_measurements
from .report import render


def save(path, text):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="prefillscope",
                                     description="Catch per-request first-token regressions.")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("verify", help="check attention logits with NumPy")
    paired = sub.add_parser("measure", help="compare two measured TTFT JSONL files by ID")
    paired.add_argument("baseline", type=Path)
    paired.add_argument("candidate", type=Path)
    paired.add_argument("--max-extra-ms", required=True, type=float)
    for mode in ("demo", "run"):
        p = sub.add_parser(mode, help="simulate a synthetic burst" if mode == "demo"
                           else "simulate tokenized JSONL")
        if mode == "run":
            p.add_argument("trace", type=Path)
        for key, value in asdict(Config()).items():
            kind = float if key.endswith(("_us", "_ms")) else int
            p.add_argument("--" + key.replace("_", "-"), type=kind, default=value)
        p.add_argument("--policy", choices=["prefix", "fair"], default="prefix")
        p.add_argument("--html", type=Path)
        p.add_argument("--json", type=Path)
        p.add_argument("--max-extra-ms", type=float, help="fail on any TTFT increase above this")
        p.add_argument("--shrink", type=Path, help="write a smaller failing JSONL trace")
    bench.configure(sub)
    optimize.configure(sub)
    args = parser.parse_args(argv)
    try:
        if args.mode == "optimize":
            return optimize.execute(args)
        if args.mode in ("bench", "explore", "gate", "sweep"):
            return bench.execute(args)
        if args.mode == "verify":
            from .oracle import verify
            result = verify()
            print(json.dumps(result, indent=2))
            return int(not result["passed"])
        threshold = args.max_extra_ms
        if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
            raise ValueError("expected a finite nonnegative threshold")
        if args.mode == "measure":
            result = measured(read_measurements(args.baseline),
                              read_measurements(args.candidate), threshold)
            print(json.dumps(result, indent=2))
            return int(not result["passed"])
        if args.shrink and threshold is None:
            raise ValueError("--shrink requires --max-extra-ms")
        cfg = Config(**{k: getattr(args, k) for k in asdict(Config())})
        demo = args.mode == "demo"
        trace = burst() if demo else load_trace(args.trace)
        data = compare(trace, cfg, "Warm burst" if demo else args.trace.name)
        base, prefix, fair = data["runs"]
        print("Simulated   p95 TTFT    max wait    overtakes    output tok/s")
        for run in data["runs"]:
            m = run["metrics"]
            print(f"{run['policy']:9} {m['p95_ttft_ms']:8.2f} ms {m['max_wait_ms']:8.2f} ms"
                  f" {m['max_overtakes']:10} {m['throughput_tps']:15.2f}")
        delta = delays(base, prefix if args.policy == "prefix" else fair)
        victim = max(delta, key=delta.get)
        print(f"{args.policy} vs fifo: largest TTFT change {delta[victim]:+.3f} ms"
              f" for {ascii(victim)}")
        failed = threshold is not None and delta[victim] > threshold
        if args.html:
            save(args.html, render(data))
        if args.json:
            save(args.json, json.dumps(data, indent=2) + "\n")
        if failed and args.shrink:
            reduced, attempts, done = reduce_trace(trace, cfg, args.policy, victim, threshold)
            save(args.shrink, "".join(json.dumps(asdict(r)) + "\n" for r in reduced))
            print(f"Reduced {len(trace)} to {len(reduced)} requests in {attempts} trials."
                  + (" Single-deletion minimal." if done else " Search capped."))
        return int(failed)
    except ImportError as exc:
        print(f"{exc}. Install NumPy for verify.", file=sys.stderr)
        return 2
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
