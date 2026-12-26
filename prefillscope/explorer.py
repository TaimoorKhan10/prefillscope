"""A portable, network-free explorer for measured benchmarks."""
import json


_RUN = ("engine", "model", "concurrency", "elapsed_ms", "peak_gpu_mib", "workload", "max_tokens")
_ROW = ("id", "ttft_ms", "latency_ms", "output_tokens", "queue_ms", "status")


def _valid(value):
    return type(value) in (int, float) and 0 <= value <= 2**53 - 1


def _text(value):
    return isinstance(value, str) and value.strip() and len(value) <= 1024


def _check(r):
    if (r["engine"] not in ("numpy-full", "numpy-kv", "ollama", "sglang", "vllm", "llamacpp")
            or not _text(r["model"]) or not _text(r["workload"])
            or not _valid(r["elapsed_ms"]) or not r["elapsed_ms"]
            or (r["peak_gpu_mib"] is not None and not _valid(r["peak_gpu_mib"]))
            or any(type(r[k]) is not int or not 0 < r[k] < 2**53
                   for k in ("concurrency", "max_tokens"))):
        raise ValueError("invalid benchmark metadata")
    for row in r["rows"]:
        tokens = row["output_tokens"]
        first, last = row["ttft_ms"], row["latency_ms"]
        if (not _text(row["id"]) or row["status"] not in ("ok", "error")
                or not _valid(row["queue_ms"])
                or (tokens is not None and (type(tokens) is not int or not _valid(tokens)))
                or any(v is not None and not _valid(v) for v in (first, last))
                or (row["status"] == "ok" and (first is None or last is None or last < first))):
            raise ValueError("invalid benchmark row")


def render(runs: list[dict]) -> str:
    """Embed only the fields used for display. Never serialize prompts or responses."""
    if not isinstance(runs, list) or len(runs) < 2:
        raise ValueError("compare at least two runs")
    clean = []
    try:
        for run in runs:
            item = {key: run[key] for key in _RUN}
            if (not isinstance(item["workload"], str) or not item["workload"]
                    or any(item[k] != runs[0][k] for k in ("workload", "max_tokens"))):
                raise ValueError("runs need the same workload and output limit")
            if not isinstance(run["rows"], list) or not run["rows"]:
                raise ValueError("empty benchmark")
            item["rows"] = [{key: row[key] for key in _ROW} for row in run["rows"]]
            _check(item)
            if len({row["id"] for row in item["rows"]}) != len(item["rows"]):
                raise ValueError("duplicate request ID")
            clean.append(item)
    except (TypeError, KeyError) as exc:
        raise ValueError("expected PrefillScope benchmark data") from exc
    payload = json.dumps(clean, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return _PAGE.replace("/*RUNS*/", payload)


_PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>PrefillScope · Benchmark explorer</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172b32;--muted:#506369;--line:#d7e0e0;--teal:#03675d;--mint:#e0f4ed;--rust:#a23b1a;
 --mono:ui-monospace,Consolas,'Liberation Mono',monospace}
body{margin:0;background:#f4f7f7;color:var(--ink);font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1240px;padding:0 3.6% 36px}
header,.brand,.bar,.controls,.legend,footer{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.bar,footer{justify-content:space-between}
header{padding:18px 0;border-bottom:1px solid var(--line)}
.brand{font-size:19px;font-weight:730;letter-spacing:-.7px}
h1,h2,p{margin:0}
h1{font-size:clamp(25px,4vw,36px);line-height:1.15;letter-spacing:-1.2px}
h2{font-size:17px;letter-spacing:-.4px}
p,small,footer,.legend,.hint,label{font-size:13px;color:var(--muted)}
p{margin:7px 0 0}
a{font-weight:600;color:var(--teal);text-underline-offset:3px}
button,select,input{font:inherit;background:white;border:1px solid #b5c4c5;color:var(--ink);border-radius:7px;padding:7px 11px;max-width:100%}
button,select,summary{cursor:pointer}
button:hover,select:hover,summary:hover{background:#f0f7f6}
button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:3px solid #007e70;outline-offset:2px}
label{display:flex;align-items:center;gap:8px}
input[type=number]{width:80px}
details,section,.pick,.metric{border-radius:12px;border:1px solid var(--line);background:white;min-width:0}
details{margin-top:16px}
summary{font-weight:610;padding:11px 18px;border-radius:12px}
.import{padding:0 18px 16px}
.import input{margin-top:10px}
#issue{color:var(--rust);font-weight:600;overflow-wrap:anywhere}
#issue:empty{display:none}
.intro{margin:29px 0 18px}
.comparison{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:14px}
.pick{padding:13px 17px;display:block;overflow-wrap:anywhere}
.pick select{width:100%;font-size:15px;font-weight:640;margin:6px 0}
.caption{font:600 11px var(--mono);letter-spacing:1px;color:var(--teal);text-transform:uppercase}
#swap{font-size:20px;line-height:1.2}
#metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:14px 0}
.metric{padding:14px 17px;overflow-wrap:anywhere}
.metric strong{display:block;font-size:clamp(19px,2.3vw,26px);letter-spacing:-.7px;margin:4px 0}
.bad{color:var(--rust)}.good{color:var(--teal)}
section{overflow:hidden}
.padded{padding:18px 20px}
.legend{margin-top:12px;gap:8px}
.swatch{width:12px;height:9px;background:#568782;border-radius:2px}
.swatch.up{background:#cf6136}
.viewport{overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}
td,th{padding:10px 18px;border-bottom:1px solid #e2e9e9}
td{font:13px var(--mono)}
td:first-child,th:first-child{text-align:left}
th{font-size:12px;font-weight:550;background:#f3f6f6;color:var(--muted);border-top:1px solid var(--line)}
.cell{width:36%;min-width:170px;padding:8px 0}
.track{position:relative;height:18px;background:linear-gradient(90deg,transparent 49.8%,#9baaad 49.8%,#9baaad 50.2%,transparent 50.2%)}
.fill{position:absolute;top:3px;height:12px;border-radius:2px;background:#568782}
.fill.up{background:#cf6136}
.name{max-width:205px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--teal);font:inherit;padding:3px 6px;vertical-align:middle;border:none;background:transparent;text-decoration:underline;text-underline-offset:3px}
tr.chosen{background:#ecf6f3}tr:hover{background:#f5faf9}
#detail{border-top:1px solid var(--line);background:#f7faf9;overflow-wrap:anywhere}
#detail strong{font-family:var(--mono)}
footer{padding:18px 2px;align-items:start}
footer span{max-width:850px}
@media(max-width:820px){#metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.padded{padding:14px}.controls{gap:8px}td,th{padding:9px 10px}}
@media(max-width:620px){
 .comparison{grid-template-columns:minmax(0,1fr);gap:6px}
 .pick,.metric{padding:11px 13px}#swap{justify-self:center;padding:3px 14px}
 .brand{font-size:17px;gap:7px}.intro{margin-top:21px}#metrics{gap:7px}
 .hint,.legend,small{font-size:12px}label{flex-wrap:wrap}.name{max-width:108px}
 .viewport table{width:100%;table-layout:fixed}td,th{padding:9px 3px;font-size:11px}
 td:first-child,th:first-child{width:30%;padding-left:7px}.cell{display:none}
 .name{width:100%;text-align:left;padding-left:0}td:last-child,th:last-child{padding-right:8px}
 .legend{display:none}
}
</style>
<main id="explorer">
<header><div class="brand"><svg width="31" height="31" viewBox="0 0 30 30" aria-hidden="true">
<rect width="30" height="30" rx="8" fill="#006b60"/>
<path d="M6 8h11M13 15h11M6 22h11" stroke="white" stroke-width="3"/>
<path d="M19 8h5M6 15h5M19 22h5" stroke="#9cebdd" stroke-width="3"/>
</svg>PrefillScope</div><a href="https://github.com/TaimoorKhan10/prefillscope" rel="noreferrer">View on GitHub ↗</a></header>
<noscript>Turn on JavaScript to compare these runs locally.</noscript>
<div class="intro"><h1>Inference benchmarks</h1><p id="subtitle"></p></div>
<div class="comparison">
 <label class="pick"><span class="caption">Baseline</span><select id="base" aria-label="Baseline run"></select><span id="left"></span></label>
 <button id="swap" title="Swap baseline and candidate" aria-label="Swap runs">⇄</button>
 <label class="pick"><span class="caption">Candidate</span><select id="test" aria-label="Candidate run"></select><span id="right"></span></label>
</div>
<label><input type="checkbox" id="queue"> Include client queue time in first token and total latency</label>
<div id="metrics"></div>
<section>
 <div class="padded">
  <div class="bar"><h2>Time to first token</h2>
   <div class="controls">
    <label>Flag delay above <input id="budget" type="number" step="any" min="0" value="0"> ms</label>
    <label>Sort by <select id="sort"><option value="delta">Largest delay</option><option value="slow">Slowest candidate</option><option value="gain">Largest gain</option><option value="id">Request ID</option></select></label>
   </div>
  </div>
  <p id="note" aria-live="polite"></p>
  <div class="legend"><span class="swatch"></span>Faster<span class="swatch up"></span>Slower · Changes use one scale across all pages. Select an ID for details.</div>
 </div>
 <div class="viewport"><table aria-label="Time to first token by request, in milliseconds">
  <thead><tr><th>Request</th><th>Base (ms)</th><th>Test (ms)</th><th class="cell" style="text-align:center">Change from baseline</th><th>Δ (ms)</th></tr></thead>
  <tbody id="pairs"></tbody>
 </table></div>
 <div class="bar padded"><small id="page"></small><div class="controls">
  <button id="prev">Previous</button><button id="next">Next</button></div></div>
 <div id="detail" class="padded" aria-live="polite"></div>
</section>
<details><summary>Compare local benchmark files</summary>
 <div class="import"><p>Choose two PrefillScope run JSON files with matching workload and output limit, up to 8 MiB each. Files stay in this tab. The first selected file becomes the baseline. Swap the runs if needed.</p>
 <input type="file" id="files" multiple accept=".json,application/json" aria-label="Choose two local runs">
 <button id="reset">Restore original runs</button></div>
</details>
<p id="issue" role="alert"></p>
<footer><span>Percentiles use nearest rank. Queue time measures dispatch delay from burst arrival. Missing or failed requests suppress aggregate timings for the affected run. Throughput uses reported output tokens and total wall time. A dash means unavailable. Repeat runs before drawing conclusions.</span></footer>
</main>
<script type="application/json" id="embedded">/*RUNS*/</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const fmt = x => x == null ? "—" : x.toLocaleString("en-US",{maximumFractionDigits:3});
const signed = x => x == null ? "—" : (x>0?"+":"")+fmt(x);
const valid = n => Number.isFinite(n) && n>=0 && n<=Number.MAX_SAFE_INTEGER;
const text = s => typeof s==="string" && s.trim() && s.length<=1024;
const engines = ["numpy-kv","numpy-full","vllm","sglang","ollama","llamacpp"];
const pageSize = 12;
let runs, pairs, selected, offset, widest;
function add(parent,tag,value,cls) {
  const el = document.createElement(tag);
  if (value != null) el.textContent=value;
  if (cls) el.className=cls;
  parent.append(el);
  return el;
}
function validate(data) {
  if (!Array.isArray(data) || data.length<2) throw Error("Choose at least two runs.");
  for (const r of data) {
    if (!r || !engines.includes(r.engine) || !text(r.model) || !text(r.workload) ||
        !Number.isSafeInteger(r.concurrency) || r.concurrency<=0 || !valid(r.elapsed_ms) ||
        r.elapsed_ms===0 || !Number.isSafeInteger(r.max_tokens) || r.max_tokens<=0 ||
        !(r.peak_gpu_mib===null || valid(r.peak_gpu_mib)) || !Array.isArray(r.rows) || !r.rows.length)
      throw Error("Invalid run metadata. Choose PrefillScope benchmark JSON.");
    if (r.workload!==data[0].workload || r.max_tokens!==data[0].max_tokens)
      throw Error("The workload or output limit differs. Compare matching files.");
    const seen = new Set();
    for (const x of r.rows) {
      if (!x || !text(x.id) || seen.has(x.id) || !["ok","error"].includes(x.status) ||
          !(x.ttft_ms===null || valid(x.ttft_ms)) || !(x.latency_ms===null || valid(x.latency_ms)) ||
          !(x.output_tokens===null || (valid(x.output_tokens) && Number.isInteger(x.output_tokens))) ||
          !valid(x.queue_ms) || (x.status==="ok" && (x.ttft_ms===null || x.latency_ms===null || x.latency_ms<x.ttft_ms)))
        throw Error("Invalid request record or duplicate ID.");
      seen.add(x.id);
    }
  }
}
function load(data) {
  validate(data);
  runs=data;
  for (const menu of [$("base"),$("test")]) {
    menu.replaceChildren();
    data.forEach((r,i)=>add(menu,"option",(i+1)+" · "+r.engine+" / "+r.model).value=i);
  }
  $("test").value=1;
  $("issue").textContent="";
  compare();
}
function timing(row,key="ttft_ms") {
  return row[key]+($("queue").checked ? row.queue_ms : 0);
}
$("queue").onchange=compare;
function summarize(r,total) {
  const rows=r.rows.filter(x=>x.status==="ok");
  const failures=total-rows.length;
  const p95=key=>failures ? null : rows.map(x=>timing(x,key)).sort((a,b)=>a-b)[Math.ceil(rows.length*.95)-1];
  const rate=failures || rows.some(x=>x.output_tokens===null) ? null :
    rows.reduce((n,x)=>n+x.output_tokens,0)*1000/r.elapsed_ms;
  return [p95("ttft_ms"),p95("latency_ms"),rate,failures];
}
function compare() {
  const a=runs[+$("base").value], b=runs[+$("test").value];
  const A=new Map(a.rows.map(r=>[r.id,r])), B=new Map(b.rows.map(r=>[r.id,r]));
  const ids=new Set([...A.keys(),...B.keys()]);
  pairs=Array.from(ids,id=>{
    const x=A.get(id), y=B.get(id);
    const d=x?.status==="ok" && y?.status==="ok" ? timing(y)-timing(x) : null;
    return {id,x,y,d};
  });
  widest=pairs.reduce((n,r)=>Math.max(n,Math.abs(r.d || 0)),0) || 1;
  const cpu=[a,b].some(r=>r.engine.startsWith("numpy-"));
  const mixed=a.model!==b.model || a.concurrency!==b.concurrency;
  $("subtitle").textContent=fmt(ids.size)+" request IDs · "+a.max_tokens+" token limit · "+
    (cpu?"NumPy runs use a tiny random-weight CPU decoder.":a.model==="prefillscope-tiny"?"CPU streaming test · tiny untrained GGUF, not a production ranking.":"Measured streaming results.")+
    (mixed?" Model or concurrency differs. Treat this comparison as exploratory.":"");
  const caption=r=>r.concurrency+" concurrent · "+fmt(r.elapsed_ms)+" ms wall time"+
    (r.peak_gpu_mib===null?"":" · "+fmt(r.peak_gpu_mib)+" MiB peak sampled across GPUs");
  $("left").textContent=caption(a);
  $("right").textContent=caption(b);
  const sa=summarize(a,ids.size), sb=summarize(b,ids.size);
  $("metrics").replaceChildren();
  ["p95 first token · ms","p95 total · ms","Output tokens / s","Failed or missing"].forEach((label,i)=>{
    const tile=add($("metrics"),"div",null,"metric");
    add(tile,"small",label);
    add(tile,"strong",fmt(sb[i]));
    const diff=sa[i]===null || sb[i]===null ? null : sb[i]-sa[i];
    const foot=add(tile,"small","Base "+fmt(sa[i])+"  ");
    if (diff!==null && diff!==0) add(foot,"b"," ("+signed(diff)+")",(i===2?diff:-diff)>0?"good":"bad");
  });
  sortRows();
}
function sortRows() {
  const mode=$("sort").value;
  pairs.sort((a,b)=>{
    if (a.d===null || b.d===null) return (b.d===null)-(a.d===null) || a.id.localeCompare(b.id);
    if (mode==="id") return a.id.localeCompare(b.id);
    if (mode==="slow") return timing(b.y)-timing(a.y);
    return mode==="gain" ? a.d-b.d : b.d-a.d;
  });
  move(0);
}
function move(to) {
  offset=to;
  selected=pairs[offset];
  draw();
}
function draw() {
  const raw=$("budget").valueAsNumber;
  const limit=Number.isFinite(raw) && raw>=0 ? raw : 0;
  const failures=pairs.filter(r=>r.d===null).length;
  const flagged=pairs.filter(r=>r.d!==null && r.d>limit).length;
  $("note").textContent=(limit===raw?"":"Using 0 ms until a valid threshold is entered. ")+
    fmt(flagged)+" above threshold · "+fmt(failures)+" incomplete pairs"+(failures?" shown first":"");
  const visible=pairs.slice(offset,offset+pageSize);
  $("pairs").replaceChildren();
  const cell=x=>!x?"Missing":x.status==="ok"?fmt(timing(x)):"Error";
  for (const r of visible) {
    const tr=add($("pairs"),"tr",null,r===selected?"chosen":"");
    const btn=add(add(tr,"td"),"button",r.id,"name");
    btn.setAttribute("aria-pressed",r===selected);
    btn.title=r.id;
    btn.onclick=()=>{selected=r;draw();$("pairs").querySelector('[aria-pressed="true"]').focus({preventScroll:true})};
    add(tr,"td",cell(r.x)); add(tr,"td",cell(r.y));
    const track=add(add(tr,"td",null,"cell"),"div",null,"track");
    const bar=add(track,"div",null,r.d>0?"fill up":"fill");
    bar.style.width=(Math.abs(r.d || 0)/widest*50)+"%";
    bar.style[r.d>0?"left":"right"]="50%";
    add(tr,"td",signed(r.d),r.d===null || r.d>limit?"bad":r.d<0?"good":"");
  }
  $("page").textContent=(offset+1)+"–"+(offset+visible.length)+" of "+pairs.length;
  $("prev").disabled=offset===0;
  $("next").disabled=offset+pageSize>=pairs.length;
  const panel=$("detail");
  panel.replaceChildren();
  add(panel,"strong",selected.id);
  for (const [name,x] of [["Base",selected.x],["Test",selected.y]]) {
    const msg=!x?"missing":x.status==="error"?"failed":
      fmt(x.queue_ms)+" ms queued · "+fmt(timing(x))+" ms to first token · "+
      fmt(timing(x,"latency_ms"))+" ms total · "+fmt(x.output_tokens)+" output tokens";
    add(panel,"p",name+" · "+msg);
  }
}
function start(data) {
  try {
    load(data);
    $("explorer").dataset.ready="true";
  } catch (e) {
    $("issue").textContent=e.message;
  }
}
for (const menu of [$("base"),$("test")]) menu.onchange=()=>{
  const other=menu===$("base")?$("test"):$("base");
  if (menu.value===other.value) other.value=(+menu.value+1)%runs.length;
  compare();
};
$("swap").onclick=()=>{
  const a=$("base").value;
  $("base").value=$("test").value;
  $("test").value=a;
  compare();
};
$("sort").onchange=sortRows;
$("budget").oninput=draw;
$("prev").onclick=()=>move(offset-pageSize);
$("next").onclick=()=>move(offset+pageSize);
$("files").onchange=async event=>{
  const files=Array.from(event.target.files);
  event.target.value="";
  if (files.length!==2 || files.some(f=>f.size>8388608)) {
    $("issue").textContent="Choose exactly two files up to 8 MiB each.";
    return;
  }
  try {
    const data=await Promise.all(files.map(async f=>JSON.parse(await f.text())));
    start(data);
  } catch {
    $("issue").textContent="Could not read these files as JSON.";
  }
};
const embedded=JSON.parse($("embedded").textContent);
$("reset").onclick=()=>start(embedded);
start(embedded);
</script>
</html>
"""
