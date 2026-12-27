"""Decision boundaries using the checked-in schema-1 CPU measurement."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from prefillscope.optimize import Limits, optimize


DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "numpy-kv.json"


class DecisionEdges(unittest.TestCase):
    def setUp(self):
        self.run = json.loads(DATA.read_text(encoding="utf8"))

    def test_queue_aware_nearest_rank_and_inclusive_budget(self):
        # 32 successes: nearest-rank p95 is the 31st burst time.
        times = sorted(row["queue_ms"] + row["ttft_ms"] for row in self.run["rows"])
        threshold = times[30]
        self.assertLess(self.run["p95_ttft_ms"], threshold - 1)
        accepted = optimize([self.run], Limits(min_runs=1, max_p95_ms=threshold))
        self.assertIsNotNone(accepted["recommendation"])
        rejected = optimize([self.run], Limits(min_runs=1, max_p95_ms=threshold - 1))
        self.assertIsNone(rejected["recommendation"])
        self.assertTrue(rejected["candidates"][0]["reasons"])

    def test_unknown_memory_is_not_zero(self):
        result = optimize([self.run], Limits(min_runs=1, max_gpu_mib=8192))
        self.assertIsNone(result["recommendation"])
        self.assertTrue(result["candidates"][0]["reasons"])

    def test_summary_and_annotations_cannot_create_another_repeat(self):
        copy = deepcopy(self.run)
        copy.update(output_tps=1, note="extra annotation")
        with self.assertRaises(ValueError):
            optimize([self.run, copy])

    def test_do_not_rank_incomparable_runs(self):
        for key, value in (("warmup", 0), ("model", "other"), ("workload", "a" * 64),
                           ("max_tokens", 64), ("architecture", "other")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                other = dict(self.run, concurrency=2, **{key: value})
                optimize([self.run, other], Limits(min_runs=1))
        with self.assertRaises(ValueError):
            optimize([self.run, dict(self.run, rows=self.run["rows"][:-1])])

    def test_malformed_row_cannot_hide_outside_tail(self):
        for key, value in (("queue_ms", float("nan")), ("queue_ms", -1),
                           ("output_tokens", True), ("latency_ms", 0),
                           ("id", "r0001"), ("status", "pending")):
            run = deepcopy(self.run)
            run["rows"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                optimize([run])

    def test_malformed_run_cannot_satisfy_evidence(self):
        for key, value in (("schema", True), ("elapsed_ms", 0), ("elapsed_ms", 1),
                           ("concurrency", False), ("rows", [None]), ("rows", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                optimize([dict(self.run, **{key: value})])

    def test_nonfinite_and_empty_limits(self):
        for key, value in (("max_error_rate", float("nan")), ("max_error_rate", 1.1),
                           ("max_p95_ms", float("inf")), ("min_runs", 0),
                           ("min_successes", 0), ("max_gpu_mib", -1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                optimize([self.run], Limits(**{key: value}))

    def test_one_slow_repeat_is_not_hidden_by_two_fast_repeats(self):
        trials = [deepcopy(self.run) for _ in range(3)]
        for trial, scale in zip(trials, (1, 1.25, 2)):
            for row in trial["rows"]:
                for key in ("queue_ms", "ttft_ms", "latency_ms"):
                    row[key] *= scale
            trial["elapsed_ms"] *= scale
            trial["output_tps"] /= scale
            trial["p95_ttft_ms"] *= scale
        budget = Limits(max_p95_ms=450)
        self.assertIsNotNone(optimize(trials)["recommendation"])
        report = optimize(trials, budget)
        self.assertIsNone(report["recommendation"])
        self.assertEqual(report, optimize(trials[::-1], budget))

    def test_partial_failure_cost_keeps_wall_time_and_excludes_failed_tokens(self):
        self.run["rows"][0].update(status="error", ttft_ms=None, latency_ms=None,
                                   output_tokens=None)
        self.run.update(errors=1, p95_ttft_ms=None, output_tps=None)
        self.assertIsNone(optimize([self.run], Limits(min_runs=1))["recommendation"])
        limits = Limits(min_runs=1, max_error_rate=1 / 32, usd_per_hour=3.60)
        result = optimize([self.run], limits)
        self.assertIsNotNone(result["recommendation"])
        choice = result["candidates"][0]
        cost = self.run["elapsed_ms"] / 1_000_000
        self.assertAlmostEqual(choice["usd_per_success"], cost / 31)
        self.assertAlmostEqual(choice["usd_per_million_tokens"], cost * 1e6 / (31 * 32))

    def test_single_token_cannot_supply_decode_time_per_token(self):
        self.run.update(engine="vllm", output_tps=None)
        self.run["rows"][0]["output_tokens"] = 1
        self.assertIsNotNone(optimize([self.run], Limits(min_runs=1))["recommendation"])
        limits = Limits(min_runs=1, max_p95_tpot_ms=500)
        self.assertIsNone(optimize([self.run], limits)["recommendation"])
