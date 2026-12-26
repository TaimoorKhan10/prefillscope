import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prefillscope.__main__ import main
from prefillscope.bench import prompt_set
from prefillscope.explorer import render

ROOT = Path(__file__).resolve().parents[1]


class Bench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "result.json"
        self.base = ROOT / "benchmarks/numpy-full.json"
        self.data = json.loads(self.base.read_text())
        self.args = ["bench", "--engine", "ollama", "--model", "test", "--requests", "3",
                     "--warmup", "0", "--out", str(self.out)]

    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return main(args)
            except SystemExit as exc:
                return exc.code

    @patch("prefillscope.bench.stream")
    def test_failure_visible(self, stream):
        ok = dict(ttft_ms=1, latency_ms=3, output_tokens=2)
        stream.side_effect = [ok, ValueError("private"), ok]
        self.assertEqual(self.invoke(*self.args), 1)
        data = json.loads(self.out.read_text())
        self.assertEqual(data["errors"], 1)
        self.assertIsNone(data["p95_ttft_ms"])
        self.assertIsNone(data["output_tps"])
        self.assertNotIn("private", str(data))

    @patch("prefillscope.bench.stream")
    def test_no_clobber(self, stream):
        self.out.write_text("preserved")
        self.assertEqual(self.invoke(*self.args), 2)
        stream.assert_not_called()
        self.assertEqual(self.out.read_text(), "preserved")

    @patch("prefillscope.bench.stream")
    def test_unknown_usage(self, stream):
        stream.return_value = dict(ttft_ms=1, latency_ms=3, output_tokens=None)
        self.assertEqual(self.invoke(*self.args, "--concurrency", "2"), 0)
        data = json.loads(self.out.read_text())
        self.assertIsNone(data["output_tps"])
        self.assertEqual([r["id"] for r in data["rows"]], ["r0000", "r0001", "r0002"])

    def test_incompatible_and_incomplete(self):
        args = ["gate", str(self.base), str(self.out), "--max-extra-ms", "1"]
        def gate():
            self.out.write_text(json.dumps(self.data))
            return self.invoke(*args)
        self.assertEqual(gate(), 0)
        self.data["rows"].pop()
        self.assertEqual(gate(), 1)
        self.data["workload"] = "changed"
        self.assertEqual(gate(), 2)

    def test_queue_regression(self):
        self.data["rows"][0]["queue_ms"] += 200
        self.out.write_text(json.dumps(self.data))
        args = ["gate", str(self.base), str(self.out), "--max-extra-ms", "100"]
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(self.invoke(*args, "--include-queue"), 1)

    def test_server_examples(self):
        a, b = [json.loads((ROOT / f"benchmarks/{name}.json").read_text())
                for name in ("ollama", "llamacpp")]
        self.assertEqual(a["workload"], b["workload"])
        for run in (a, b):
            self.assertEqual(len(run["rows"]), 12)
            self.assertTrue(all(r["output_tokens"] == 8 for r in run["rows"]))
        self.assertIn("prefillscope-tiny", render([a, b]))

    def test_bad_budget(self):
        for value in ("NaN", "-1", "inf"):
            self.assertEqual(self.invoke("gate", str(self.base), str(self.base),
                                        "--max-extra-ms", value), 2)

    def test_bounds(self):
        for flag in ("--port", "--concurrency", "--max-tokens", "--timeout"):
            self.assertEqual(self.invoke(*self.args, flag, "0"), 2)
        self.out.write_text('{"prompt":"x","unknown":1}')
        with self.assertRaises(ValueError):
            prompt_set(self.out, 1)

    def test_explorer_escaping(self):
        self.data["rows"][0].update(id="</script><script>", prompt="secret")
        page = render([self.data, self.data])
        self.assertNotIn("</script><script>", page)
        self.assertNotIn("secret", page)
        self.data["rows"][1]["ttft_ms"] = -1
        with self.assertRaises(ValueError):
            render([self.data, self.data])
