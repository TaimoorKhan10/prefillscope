from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from prefillscope.__main__ import main
from prefillscope.optimize import Limits, optimize


def sample(level, elapsed, ttft, variant="default"):
    rows = [dict(id=f"r{i:04}", queue_ms=1, ttft_ms=ttft, latency_ms=ttft + 4,
                 output_tokens=3, status="ok") for i in range(4)]
    return dict(engine="sglang", variant=variant, concurrency=level, schema=1,
                model="test", max_tokens=3, warmup=1, workload="b" * 64,
                errors=0, rows=rows, elapsed_ms=elapsed, gpu_samples=2,
                peak_gpu_mib=1024, python="3.10", architecture="x86_64")


class Decision(unittest.TestCase):
    def test_frontier_and_feasibility(self):
        runs = [sample(1, 110, 5), sample(2, 80, 10), sample(3, 95, 12), sample(4, 60, 16)]
        limits = Limits(min_runs=1, min_successes=4, max_p95_ms=11, max_gpu_mib=1024,
                        max_p95_tpot_ms=2)
        result = optimize(runs, limits)
        self.assertEqual(result["recommendation"], "sglang/default/c2")
        self.assertEqual(result["pareto"], ["sglang/default/c2", "sglang/default/c1"])
        self.assertEqual(result, optimize(runs[::-1], limits))
        result = optimize(runs, Limits(min_runs=1, min_successes=4))
        self.assertEqual(result["recommendation"], "sglang/default/c4")
        self.assertEqual(len(result["pareto"]), 3)

    def test_tie_prefers_lower_concurrency_then_label(self):
        a, b = sample(2, 100, 7, "a"), sample(1, 100, 7, "b")
        b["rows"][0]["ttft_ms"] = 6
        limits = Limits(min_runs=1, min_successes=4)
        self.assertEqual(optimize([a, b], limits)["recommendation"], "sglang/b/c1")
        a["concurrency"] = 1
        self.assertEqual(optimize([b, a], limits)["recommendation"], "sglang/a/c1")

    def test_unknown_or_excess_tokens(self):
        limits = Limits(min_runs=1, min_successes=1)
        run = sample(1, 100, 5)
        run["rows"][0]["output_tokens"] = None
        self.assertIsNone(optimize([run], limits)["recommendation"])
        run["rows"][0]["output_tokens"] = 4
        with self.assertRaises(ValueError):
            optimize([run], limits)

    def test_missing_repeat_or_bad_gpu_evidence(self):
        run = sample(1, 100, 5)
        for opts in ({"min_runs": 2}, {"max_gpu_mib": 1000}, {"max_p95_tpot_ms": 1}):
            limits = Limits(min_successes=1, **{"min_runs": 1, **opts})
            self.assertIsNone(optimize([run], limits)["recommendation"])
        with self.assertRaises(ValueError):
            optimize([dict(run, gpu_samples=0)])

    def test_cli_real_corpus_and_private_report(self):
        paths = sorted((Path(__file__).resolve().parents[1] / "benchmarks/burst").glob("*.json"))
        self.assertEqual(len(paths), 9)
        with TemporaryDirectory() as folder:
            html = Path(folder) / "view.html"
            args = ["optimize", *map(str, paths), "--max-p95-ms", "200", "--html", str(html)]
            with redirect_stdout(StringIO()) as log:
                self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(log.getvalue())["recommendation"], "numpy-kv/default/c1")
            self.assertIn("numpy-kv/default/c1", html.read_text(encoding="utf8"))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                main(args)
            self.assertEqual(caught.exception.code, 2)
            with redirect_stdout(StringIO()) as log:
                self.assertEqual(main(["optimize", *map(str, paths), "--max-p95-ms", "100"]), 1)
            self.assertIsNone(json.loads(log.getvalue())["recommendation"])

    def test_input_bounds_and_ambiguous_json(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            for data in ('{"key":0,"key":1}', " " * (1024**2 + 1), "[]", "[", "null"):
                path.write_text(data)
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                    main(["optimize", str(path)])
                self.assertEqual(caught.exception.code, 2)
