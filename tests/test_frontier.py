import unittest

from prefillscope.frontier import render


def example():
    run = dict(successes=20, tps=105, p95_ms=30, error_rate=0, peak_gpu_mib=None,
               digest="9" * 64, prompt="private")
    a = dict(id="numpy-kv/default/2", reasons=[], median_tps=105, worst_p95_ms=30, runs=[run])
    b = dict(a, id="numpy-kv/default/4", reasons=["TTFT above limit"], median_tps=120,
             worst_p95_ms=46, runs=[dict(run, tps=120, p95_ms=46)])
    return dict(recommendation=a["id"], pareto=[a["id"]], limits=dict(max_p95_ms=40),
                candidates=[a, b])


class Frontier(unittest.TestCase):
    def test_links_and_disclosures(self):
        html = render(example())
        self.assertIn('href="#run1"', html)
        self.assertIn('id="run1"', html)
        self.assertIn('class="selected" open', html)
        self.assertIn('TTFT above limit', html)
        self.assertIn("TTFT limit", html)
        self.assertIn("999999999999", html)
        self.assertNotIn("private", html)

    def test_no_selection_and_missing_values(self):
        data = example()
        data.update(recommendation=None, pareto=[])
        for c in data["candidates"]:
            c.update(median_tps=None, reasons=["missing tokens"])
        html = render(data)
        self.assertIn("No recommendation", html)
        self.assertNotIn("<svg", html)
        self.assertEqual(html.count("missing tokens"), 2)

    def test_escape_all_labels(self):
        data = example()
        attack = '"><script>bad()</script>'
        data["recommendation"] = attack
        data["candidates"][0]["id"] = attack
        data["candidates"][1]["reasons"] = [attack]
        data["limits"][attack] = 1
        html = render(data)
        self.assertNotIn("<script", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("default-src 'none'", html)
