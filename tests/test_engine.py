import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest

from prefillscope.__main__ import main
from prefillscope.audit import burst, compare, delays, load_trace, reduce_trace
from prefillscope.engine import Config, POLICIES, Request, simulate
from prefillscope.measure import measured, read_measurements
from prefillscope.report import render


class Engine(unittest.TestCase):
    def test_service_time(self):
        r = Request("a", 10, (1, 2, 3), 3)
        cfg = Config(budget=2, step_us=10, decode_us=50, prefill_us=20)
        row = simulate([r], cfg, "fifo")["requests"][0]
        self.assertEqual(row["first_ms"], 10.08)
        self.assertEqual(row["end_ms"], 10.2)

    def test_parent_sensitive_cache(self):
        prompts = [(1, 2, 3), (1, 2, 3), (4, 2, 3), (1, 2, 9), (1, 2, 3, 9)]
        trace = [Request(str(i), i, t, 1) for i, t in enumerate(prompts)]
        run = simulate(trace, Config(block_size=1, batch=1), "fifo")
        self.assertEqual([r["cached"] for r in run["requests"]], [0, 2, 0, 2, 3])

    def test_eviction(self):
        trace = [Request(str(i), i, (n, n), 1) for i, n in enumerate([1, 2, 1])]
        run = simulate(trace, Config(block_size=1, blocks=2), "fifo")
        self.assertEqual(run["metrics"]["evictions"], 4)
        self.assertEqual(run["metrics"]["hit_pct"], 0)

    def test_memory_stalls_admission(self):
        trace = [Request(str(i), 0, (i,), 3) for i in range(3)]
        rows = simulate(trace, Config(block_size=1, blocks=3), "fifo")["requests"]
        self.assertEqual(rows[1]["start_ms"], rows[0]["end_ms"])

    def test_random_invariants(self):
        rng = random.Random(9)
        for _ in range(24):
            cfg = Config(block_size=2, blocks=8, batch=4, budget=rng.randint(4, 10))
            trace = [Request(str(i), rng.randrange(5), tuple(rng.choices(range(3),
                             k=rng.randint(1, 11))), rng.randint(1, 6)) for i in range(18)]
            for policy in POLICIES:
                result = simulate(trace, cfg, policy)
                self.assertLessEqual(result["metrics"]["peak_blocks"], 8)
                self.assertEqual(len(result["requests"]), len(trace))
                for r in result["requests"]:
                    self.assertTrue(r["arrival_ms"] <= r["start_ms"] < r["first_ms"] <= r["end_ms"])
                    self.assertLess(r["cached"], r["prompt"])
                    self.assertEqual(r["cached"] % 2, 0)

    def test_tail_and_aging(self):
        fifo, prefix, fair = compare(burst(), Config(), "demo")["runs"]
        self.assertLess(prefix["metrics"]["p95_ttft_ms"], fifo["metrics"]["p95_ttft_ms"])
        self.assertEqual(prefix["metrics"]["max_overtakes"], 40)
        self.assertAlmostEqual(delays(fifo, prefix)["cold-search"], 134.78)
        self.assertAlmostEqual(max(delays(fifo, fair).values()), 6.74)
        self.assertEqual(simulate(burst(), Config(age_ms=0), "fair")["requests"], fifo["requests"])

    def test_minimized_witness(self):
        def fails(trace):
            a, b, _ = compare(trace, Config(), "trial")["runs"]
            return delays(a, b)["cold-search"] > 20
        trace, _, done = reduce_trace(burst(), Config(), "prefix", "cold-search", 20)
        self.assertTrue(done and fails(trace))
        for i, req in enumerate(trace):
            if req.id != "cold-search":
                self.assertFalse(fails(trace[:i] + trace[i+1:]))
        self.assertFalse(reduce_trace(burst(), Config(), "prefix", "cold-search", 20, 1)[2])

    def test_validation(self):
        for kwargs in (dict(budget=1), dict(blocks=0), dict(age_ms=float("nan"))):
            with self.assertRaises(ValueError):
                Config(**kwargs)
        for trace in ([], burst()[:1] * 2, burst()):
            with self.assertRaises(ValueError):
                simulate(trace, Config(blocks=1), "fifo")

    def test_safe_report(self):
        name = "</script><script>alert(1)"
        html = render(compare([Request(name, 0, (1,), 1)], Config(), name))
        self.assertNotIn(name, html)
        self.assertIn("default-src 'none'", html)

    def test_measure(self):
        result = measured({"a": 10, "b": 20}, {"b": 0, "a": 30}, 15)
        self.assertEqual(result["regressions"], [{"id": "a", "extra_ms": 20}])
        self.assertTrue(measured({"a": 1}, {"a": 11}, 10)["passed"])
        for candidate in ({"a": 1}, {"a": 1, "b": None}):
            result = measured({"a": 1, "b": 1}, candidate, 20)
            self.assertFalse(result["passed"])
            self.assertIsNone(result["candidate_p95_ms"])
        with self.assertRaises(ValueError):
            measured({"a": 1}, {"b": 2}, 0)

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad"
            for text in ('{"id":"a","ttft_ms":NaN}', '{"id":"a","ttft_ms":1}\n' * 2, '[]'):
                p.write_text(text)
                for reader in (load_trace, read_measurements):
                    with self.assertRaises(ValueError):
                        reader(p)

    def test_replay_cli(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            path = str(Path(d) / "repro.jsonl")
            gate = ["--max-extra-ms", "20"]
            self.assertEqual(main(["demo", *gate, "--shrink", path]), 1)
            self.assertEqual(main(["run", path, *gate]), 1)
            self.assertEqual(main(["demo", *gate, "--policy", "fair"]), 0)
            self.assertEqual(len(load_trace(Path(path))), 9)
