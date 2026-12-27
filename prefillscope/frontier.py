"""Offline view of optimizer decisions. Display only, with no executable code."""
from html import escape


def _number(value):
    if value is None:
        return "—"
    return f'<span title="{escape(str(value))}">{value:.5g}</span>'


def _plot(points, budget):
    # Retain incomplete candidates in the evidence section, never draw missing
    # observations at zero. Axes start at zero even for a single observation.
    visible = [(i, c, state) for i, c, state in points
               if c["median_tps"] is not None and c["worst_p95_ms"] is not None]
    if not visible:
        return "<p>No complete pairs of throughput and latency measurements.</p>"
    xmax = max(c["worst_p95_ms"] for _, c, _ in visible) or 1
    ymax = max(c["median_tps"] for _, c, _ in visible) or 1
    parts = ['<svg viewBox="0 0 680 286" aria-label="Measured throughput versus latency">',
             '<text x="74" y="17">Median output tokens/s</text>',
             '<text x="654" y="280" text-anchor="end">Worst burst p95 TTFT (ms)</text>']
    for i in range(5):
        x, y = 74 + 145 * i, 232 - 50 * i
        parts.append(f'<path d="M74 {y}H654 M{x} 32V232" stroke="#d5dcd7"/>'
                     f'<text x="65" y="{y+5}" text-anchor="end">{ymax*i/4:.3g}</text>'
                     f'<text x="{x}" y="256" text-anchor="middle">{xmax*i/4:.3g}</text>')
    if budget is not None and 0 <= budget <= xmax:
        x = 74 + 580 * (budget / xmax)
        parts.append(f'<path d="M{x} 25V240" stroke="#9b461c" stroke-dasharray="4 4">'
                     '<title>TTFT limit</title></path>')
    # Paint the recommendation last so it remains selectable for exact ties.
    for i, c, state in sorted(visible, key=lambda p: p[2] == "selected"):
        x = 74 + 580 * (c["worst_p95_ms"] / xmax)
        y = 232 - 200 * (c["median_tps"] / ymax)
        shape = {"excluded": '<path d="M-6 -6L6 6M6 -6L-6 6" stroke="#9b461c" stroke-width="3"/>',
                 "selected": '<path d="M0 -10L10 0L0 10L-10 0Z" fill="#005747"/>',
                 "frontier": '<circle r="6" fill="#fff" stroke="#005747" stroke-width="3"/>',
                 "feasible": '<circle r="5" fill="#667580"/>'}[state]
        label = escape(f'{c["id"]} · {state} · {c["median_tps"]:.5g} tok/s · '
                       f'{c["worst_p95_ms"]:.5g} ms')
        parts.append(f'<a href="#run{i}" aria-label="{label}"><title>{label}</title>'
                     f'<g transform="translate({x} {y})"><circle r="11" fill="transparent"/>'
                     f'{shape}</g></a>')
    parts.append('</svg><p>◆ Selected　○ Pareto　● Other feasible　× Excluded</p>'
                 f'<p>{len(visible)} of {len(points)} plotted. Select a point to inspect its runs. '
                 'The dashed line marks the TTFT limit when in range.</p>')
    return "".join(parts)


def _evidence(i, c, state):
    rows = []
    for number, run in enumerate(c["runs"], 1):
        cells = "".join(f"<td>{_number(run.get(k))}</td>" for k in
                        ("successes", "tps", "p95_ms", "p95_tpot_ms", "error_rate", "peak_gpu_mib"))
        digest = escape(run.get("digest", ""))
        rows.append(f'<tr><th scope="row" title="{digest}">{number}</th><td title="{digest}">{digest[:12]}</td>{cells}</tr>')
    cost = c.get("usd_per_million_tokens")
    price = "" if cost is None else f"<p>USD per million output tokens · {_number(cost)}</p>"
    if c.get("usd_per_success") is not None:
        price += f'<p>USD per successful request · {_number(c["usd_per_success"])}</p>'
    reasons = " · ".join(escape(reason) for reason in c["reasons"])
    return f"""<details class="{state}"{' open' if state == 'selected' else ''}>
<summary><b>{escape(c['id'])}</b><em>{state}</em>
<span>{_number(c['median_tps'])} tok/s</span><span>{_number(c['worst_p95_ms'])} ms</span></summary>
<div id="run{i}">{price}<div class="scroll" tabindex="0">
<table><caption>Run measurements · {escape(c['id'])}</caption>
<thead><tr><th>Run</th><th>SHA-256</th><th>OK</th><th>tok/s</th><th>p95 TTFT ms</th>
<th>p95 TPOT ms</th><th>Error rate</th><th>GPU MiB</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div></div></details>""" + (
        f'<p class="reason">{reasons}</p>' if reasons else "")


def render(report: dict) -> str:
    """Render a trusted optimizer result, escaping all variable text."""
    choice = report["recommendation"]
    points = []
    for i, c in enumerate(report["candidates"]):
        state = ("selected" if c["id"] == choice else "excluded" if c["reasons"]
                 else "frontier" if c["id"] in report["pareto"] else "feasible")
        points.append((i, c, state))
    limits = " · ".join(escape(f"{k.replace('_', ' ')} {v}")
                        for k, v in report["limits"].items() if v is not None)
    context = report.get("context", {})
    identity = " · ".join(escape(str(context[k])) for k in ("model", "workload") if k in context)
    heading = "No recommendation" if choice is None else f"Selected · {escape(choice)}"
    return (_HEAD + f'<header>PrefillScope / Measured configurations</header><h1>{heading}</h1>'
            + f'<p>{identity}</p><p>{limits}</p>' + _plot(points, report["limits"].get("max_p95_ms"))
            + '<h2>Evidence</h2><p>Median output rate and worst queue-inclusive p95 TTFT '
              'across runs. A dash indicates missing data.</p>'
            + "".join(_evidence(*point) for point in points)
            + '<p><a href="#top">Back to overview ↑</a></p></main></html>')


_HEAD = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>PrefillScope · Measured configurations</title>
<style>
body{margin:0;background:#fbfcfa;color:#172c2c;font:16px/1.5 system-ui,sans-serif}
main{margin:auto;max-width:860px;padding:4vw;overflow-wrap:anywhere}
header,em{color:#005747;font:600 13px monospace;text-transform:uppercase;letter-spacing:.05em}
h1,h2{line-height:1.15;letter-spacing:-.03em;margin-bottom:.45em}
p{color:#465553;font-size:14px;margin:.5em 0 1em}
svg{display:block;width:100%;margin-top:2em;fill:#354747;font:14px system-ui}
a{color:#005747}a:hover g,a:focus g{stroke:#253847;stroke-width:2}
details{border-top:1px solid #c4cecb;padding:.7em}
summary{cursor:pointer;display:grid;grid-template-columns:2fr 1fr 1fr 1fr;gap:.5em;align-items:center}
summary span{text-align:right;font:14px monospace}
summary b:before{content:"+ ";color:#005747}details[open] b:before{content:"− "}
.selected,details:has(:target){background:#e4f2ec}
.reason,.excluded em{color:#8b3617}.reason{padding-left:.8em;margin-top:0}
.scroll{overflow:auto}table{width:100%;white-space:nowrap;font:14px monospace;border-collapse:collapse}
caption{text-align:left;white-space:normal;padding:1em 0;font:600 14px system-ui}
th,td{text-align:right;padding:.6em;border-top:1px solid #d5dcd7}th:first-child{text-align:left}
:target{scroll-margin-top:6em}*:focus-visible{outline:2px solid #2056a2}
@media(max-width:620px){summary{grid-template-columns:1fr 1fr}summary span{text-align:left}
svg{font-size:17px}em{text-align:right}}
@media print{details>*{display:block}.scroll{overflow:visible}table{font-size:10px}}
</style><main id="top" data-ready="true">"""
