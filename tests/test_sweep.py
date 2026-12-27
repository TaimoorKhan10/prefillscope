import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prefillscope.__main__ import main


class Sweep(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "runs"
        self.args = ["sweep", "--engine", "vllm", "--model", "local",
                     "--out", str(self.out), "--timeout", "3.5"]

    def invoke(self, *args):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            try:
                result = main(self.args + list(args))
            except SystemExit as exc:
                return exc.code, None
        return result, json.loads(stdout.getvalue())

    @patch("prefillscope.bench.stream")
    def test_rotation_and_workload_snapshot(self, stream):
        path = self.root / "prompts.jsonl"
        path.write_text('{"prompt":"secret"}\n' * 3)

        def respond(*args):
            if path.exists():
                path.unlink()
            return dict(ttft_ms=1, latency_ms=2, output_tokens=2)

        stream.side_effect = respond
        self.assertEqual(self.invoke("--levels", "1", "2", "3", "--prompts", str(path),
                                     "--variant", "cache.off-1"),
                         (0, {"runs": 9, "errors": 0}))
        self.assertEqual(stream.call_count, 36)  # Three requests plus one warmup per run.
        files = sorted(self.out.glob("*.json"))
        runs = [json.loads(p.read_text()) for p in files]
        self.assertEqual([r["concurrency"] for r in runs], [1, 2, 3, 2, 3, 1, 3, 1, 2])
        self.assertEqual(len({r["workload"] for r in runs}), 1)
        self.assertTrue(all(r["variant"] == "cache.off-1" and r["timeout_s"] == 3.5
                            for r in runs))
        self.assertNotIn("secret", str(runs))
        if os.name == "posix":
            for p in [self.out, *files]:
                self.assertEqual(p.stat().st_mode & 0o077, 0)

    @patch("prefillscope.bench.stream", side_effect=ValueError("private"))
    def test_failures_are_saved_and_counted(self, stream):
        self.assertEqual(self.invoke("--levels", "1", "2", "--requests", "2",
                                     "--warmup", "0", "--repeats", "2"),
                         (1, {"runs": 4, "errors": 8}))
        files = list(self.out.glob("*.json"))
        self.assertEqual(len(files), 4)
        for p in files:
            self.assertEqual(json.loads(p.read_text())["errors"], 2)
            self.assertNotIn("private", p.read_text())

    @patch("prefillscope.bench.stream")
    def test_reject_before_traffic(self, stream):
        for flags in [("0",), ("33",), ("13", "--requests", "12"), ("2", "2"), ("1", "--repeats", "0"),
                      ("1", "2", "--repeats", "33"), ("1", "--timeout", "nan"),
                      ("1", "--variant", "a/b"), ("1", "--variant", "x" * 49)]:
            with self.subTest(flags=flags):
                self.assertEqual(self.invoke("--levels", *flags)[0], 2)
                self.assertFalse(self.out.exists())
        self.out.mkdir()
        self.assertEqual(self.invoke("--levels", "1")[0], 2)
        stream.assert_not_called()

    @patch("prefillscope.bench.stream")
    def test_default_burst_meets_optimizer_minimum(self, stream):
        from prefillscope.optimize import Limits
        stream.return_value = dict(ttft_ms=1, latency_ms=2, output_tokens=2)
        self.assertEqual(self.invoke("--levels", "1")[0], 0)
        runs = [json.loads(p.read_text()) for p in self.out.glob("*.json")]
        self.assertGreaterEqual(len(runs), Limits().min_runs)
        for run in runs:
            self.assertGreaterEqual(len(run["rows"]), Limits().min_successes)
            self.assertEqual(run["variant"], "default")
