"""Standalone scheduling report. Rendering uses only the standard library."""

import json


def render(data):
    """Return an offline HTML document. Never interpolate workload names into markup."""
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return _PAGE.replace("/*DATA*/", payload)


_PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>PrefillScope · Scheduling report</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172328;--muted:#50636a;--line:#dbe3e3;--teal:#007269;--wash:#e9f6f3;
 --wait:#b6c3cc;--fill:#efa54a;--gen:#008a7d;--mono:ui-monospace,Consolas,monospace}
body{margin:0;background:#f4f7f7;color:var(--ink);font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1280px;padding:0 3.5% 28px;margin:auto}
header,.bar,.pager,.brand,.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.bar{justify-content:space-between}
header{height:72px;border-bottom:1px solid var(--line)}
.brand{font-size:19px;font-weight:730;letter-spacing:-.7px}
.brand span{font-size:13px;font-weight:450;letter-spacing:0;color:var(--muted);border-left:1px solid var(--line);padding-left:14px}
small,.legend,.pager,footer{font-size:12px;color:var(--muted)}
.tag{font:600 11px var(--mono);letter-spacing:1px;text-transform:uppercase;color:var(--teal)}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(23px,3vw,34px);letter-spacing:-1.1px;overflow-wrap:anywhere;line-height:1.25}
h2{font-size:16px;letter-spacing:-.35px}
h3{font:600 18px var(--mono);overflow-wrap:anywhere;margin:9px 0 16px}
p{color:var(--muted);margin-top:5px}
.intro{padding:26px 0 22px;align-items:end}
details{background:white;border:1px solid var(--line);border-radius:8px;padding:8px 14px}
details[open]{width:100%}
summary{font-weight:550;font-size:13px;cursor:pointer}
section,aside{background:white;border:1px solid var(--line);border-radius:12px;min-width:0}
.scroll{overflow-x:auto;border-radius:12px}
table{border-collapse:collapse;white-space:nowrap;text-align:right;width:100%}
th,td{padding:12px 11px;border-bottom:1px solid var(--line)}
th{font-size:12px;font-weight:550;color:var(--muted)}
th:first-child,td:first-child{text-align:left}
tr:last-child td{border:0}
tbody tr{cursor:pointer}
tbody tr:hover{background:#f6fafa}
tbody tr.active{background:var(--wash);box-shadow:inset 3px 0 var(--teal)}
button,select{background:white;color:var(--ink);font:500 13px system-ui;border:1px solid #ced9da;border-radius:6px;padding:6px 9px;cursor:pointer}
button:disabled{opacity:.45;cursor:default}
button:enabled:hover,select:hover{background:#f1f6f6}
:focus-visible{outline:2px solid #1262ba;outline-offset:1px}
td button,td button:enabled:hover{background:none;border:0;padding:2px 0;font:600 14px var(--mono)}
td button:before{content:"";display:inline-block;vertical-align:-1px;width:10px;height:10px;border:1px solid #899da1;border-radius:50%;margin-right:9px}
.active button:before{background:var(--teal);border-color:var(--teal);box-shadow:inset 0 0 0 2px white}
.delta{font-size:12px;color:var(--muted);min-width:62px;display:inline-block;margin-left:7px}
.better{color:var(--teal)}
.worse{color:#9c4713}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:16px;margin:16px 0}
.panel,aside{padding:20px}
.legend{margin:14px 0 4px;gap:16px}
.key{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px}
#plot svg{display:block;width:100%;font:11px var(--mono);fill:var(--muted)}
g[role]{cursor:pointer}
g[role]:hover .bg{fill:#f1f7f6}
g[aria-pressed=true] .bg{fill:var(--wash)}
g[aria-pressed=true] text{font-weight:bold;fill:var(--teal)}
.pager{justify-content:flex-end;margin-top:12px;gap:7px}
.pager span{margin-right:auto}
dl{margin:12px 0 0}
dl div{display:flex;justify-content:space-between;gap:8px;padding:6px 0}
dt{font-size:13px;color:var(--muted)}
dd{margin:0;font:13px/1.5 var(--mono)}
#config{display:flex;gap:8px 24px;flex-wrap:wrap}
hr{border:0;border-top:1px solid var(--line);margin:15px 0}
footer{margin:14px 0}
@media(max-width:920px){.grid{grid-template-columns:1fr}th,td{padding:11px 12px}aside,.panel{padding:14px}}
@media(max-width:550px){.brand span{display:none}.intro{padding:16px 0}.grid{gap:10px}header{height:58px}}
</style>
<main>
 <header>
  <div class="brand"><svg width="29" height="29" viewBox="0 0 30 30" aria-hidden="true">
   <rect width="30" height="30" fill="#007269" rx="7"/>
   <path d="M6 8h11M13 15h11M6 22h11" stroke="white" stroke-width="3"/>
   <path d="M19 8h5M6 15h5M19 22h5" stroke="#9cebdd" stroke-width="3"/>
  </svg>PrefillScope<span>Scheduling report</span></div>
  <div class="tag">Simulated inference</div>
 </header>
 <div class="bar intro">
  <div><h1 id="workload"></h1><p id="subtitle"></p></div>
  <details><summary>Model settings</summary><dl id="config"></dl></details>
 </div>
 <section class="scroll" aria-label="Policy comparison">
  <table>
   <thead><tr><th>Policy</th><th>p95 first token</th><th>Max wait</th><th>Max overtakes</th><th>p95 latency</th><th>Output tok/s</th>
    <th>Cache hit</th><th>Evictions</th><th>Peak blocks</th></tr></thead>
   <tbody id="policies"></tbody>
  </table>
 </section>
 <div class="grid">
  <section class="panel">
   <div class="bar">
    <h2 id="chartTitle"></h2>
    <select aria-label="Order requests" id="sort">
     <option value="arrival">Arrival order</option>
     <option value="ttft">Slowest first token</option>
     <option value="delta">Largest delay vs fifo</option>
     <option value="passes">Most overtakes</option>
     <option value="queue">Longest queue</option>
    </select>
   </div>
   <div class="legend"><span><i class="key" style="background:var(--wait)"></i>Queue</span>
    <span><i class="key" style="background:var(--fill)"></i>To first token</span>
    <span><i class="key" style="background:var(--gen)"></i>Remaining output</span></div>
   <div id="plot"></div>
   <div class="pager"><span id="range"></span>
    <button id="prev">Previous</button><button id="next">Next</button></div>
  </section>
  <aside id="detail" aria-live="polite">
   <div class="tag">Selected request</div><h3 id="rid"></h3>
   <dl id="times"></dl><hr><dl id="tokens"></dl><hr>
   <h2>Time to first token</h2><dl id="compare"></dl>
  </aside>
 </div>
 <footer>All times are modeled estimates in milliseconds. Compare policies under the same assumptions.
 The waterfall shows elapsed time, including gaps between scheduling steps.</footer>
</main>
<script type="application/json" id="data">/*DATA*/</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {workload,config,runs} = JSON.parse($("data").textContent);
const fmt = value => value.toLocaleString("en-US",{maximumFractionDigits:3});
const ms = value => fmt(value) + " ms";
const ttft = r => r.first_ms-r.arrival_ms;
const queue = r => r.start_ms-r.arrival_ms;
const size = 12;
let run = runs.find(c=>c.policy==="prefix") || runs[0], offset = 0, selected = 0, order = [];

function add(parent, tag, value) {
  const e = document.createElement(tag);
  e.textContent = value;
  parent.append(e);
  return e;
}
function list(id, rows) {
  const dl = $(id);
  dl.replaceChildren();
  for (const [key,value] of rows) {
    const row = add(dl,"div","");
    add(row,"dt",key);
    add(row,"dd",value);
  }
}
$("workload").textContent = workload;
$("subtitle").textContent = fmt(run.requests.length)+" requests · Select a policy to inspect its timeline. Changes in time to first token are relative to FIFO.";
list("config",[
 ["KV blocks",config.blocks],["Tokens/block",config.block_size],["Batch",config.batch],
 ["Token budget",config.budget],["Prefill",config.prefill_us+" µs"],["Decode",config.decode_us+" µs"],
 ["Step",config.step_us+" µs"],["Age threshold",ms(config.age_ms)]
]);

for (const choice of runs) {
  const m = choice.metrics;
  const row = $("policies").insertRow();
  const button = add(row.insertCell(),"button",choice.policy);
  const cell = add(row,"td",ms(m.p95_ttft_ms));
  const base = runs[0].metrics.p95_ttft_ms;
  if (base > 0) {
    const d = (m.p95_ttft_ms/base-1)*100;
    const delta = add(cell,"span",choice===runs[0] ? "base" : (d>0?"+":"")+fmt(+d.toFixed(1))+"%");
    delta.className = "delta "+(d<0?"better":d>0?"worse":"");
  }
  for (const value of [ms(m.max_wait_ms),fmt(m.max_overtakes),ms(m.p95_latency_ms),fmt(m.throughput_tps),fmt(m.hit_pct)+"%",
                       fmt(m.evictions),fmt(m.peak_blocks)]) add(row,"td",value);
  row.onclick = () => {
    run = choice;
    reorder(true);
  };
}

function details() {
  const r = run.requests[selected];
  if (!r) return;
  $("rid").textContent = r.id;
  list("times",[["Arrival",ms(r.arrival_ms)],["In queue",ms(queue(r))],["Overtaken by",r.overtakes+" later arrivals"],
    ["Start to first token",ms(r.first_ms-r.start_ms)],["Remaining output",ms(r.end_ms-r.first_ms)],
    ["Total latency",ms(r.end_ms-r.arrival_ms)]]);
  list("tokens",[["Prompt tokens",fmt(r.prompt)],["Cached tokens",fmt(r.cached)],["Output tokens",fmt(r.output)]]);
  list("compare",runs.map(c=>{
    const value = ttft(c.requests[selected]);
    const gap = value-ttft(runs[0].requests[selected]);
    const label = c===runs[0] ? "base" : (gap>0?"+":"")+ms(gap);
    return [c.policy,ms(value)+" ("+label+")"];
  }));
}
function svg(parent, tag, attrs, label) {
  const e = document.createElementNS("http://www.w3.org/2000/svg",tag);
  for (const [k,v] of Object.entries(attrs)) e.setAttribute(k,v);
  if (label!=null) e.textContent = label;
  parent.append(e);
  return e;
}
function draw() {
  const plot = $("plot");
  plot.replaceChildren();
  const page = order.slice(offset,offset+size);
  $("range").textContent = (page.length?offset+1:0)+"–"+(offset+page.length)+" of "+order.length;
  $("prev").disabled = offset===0;
  $("next").disabled = offset+size>=order.length;
  if (!page.length) return;
  const width = Math.max(240,plot.clientWidth);
  const left = width<480 ? 78 : 132, right = width-14;
  const height = 40+page.length*31;
  const chart = svg(plot,"svg",{viewBox:"0 0 "+width+" "+height,role:"group","aria-label":"Request timeline in milliseconds"});
  const span = runs.flatMap(c=>page.map(i=>c.requests[i]));
  const min = Math.min(...span.map(r=>r.arrival_ms));
  const max = Math.max(...span.map(r=>r.end_ms));
  const x = t => left+(t-min)/(max-min||1)*(right-left);
  const ticks = Math.min(6,Math.max(1,Math.floor((right-left)/100)));
  svg(chart,"text",{x:5,y:22},"Time (ms)");
  for (let j=0;j<=ticks;j++) {
    const value = min+(max-min)*j/ticks;
    svg(chart,"line",{x1:x(value),x2:x(value),y1:30,y2:height,stroke:"#e1e8e8"});
    svg(chart,"text",{x:x(value),y:22,"text-anchor":j===0?"start":j===ticks?"end":"middle"},fmt(value));
  }
  page.forEach((i,j)=>{
    const r = run.requests[i], name = String(r.id);
    const y = 36+j*31;
    const group = svg(chart,"g",{role:"button",tabindex:0,"aria-label":name+", first token "+ms(ttft(r)),
                                 "aria-pressed":selected===i});
    svg(group,"title",{},name+" · "+ms(r.end_ms-r.arrival_ms)+" total");
    svg(group,"rect",{class:"bg",x:0,y,width,height:29,rx:4,fill:"transparent"});
    const n = width<480?9:17;
    svg(group,"text",{x:5,y:y+19},name.length>n?name.slice(0,n-1)+"…":name);
    for (const [a,b,color] of [[r.arrival_ms,r.start_ms,"wait"],[r.start_ms,r.first_ms,"fill"],
                               [r.first_ms,r.end_ms,"gen"]]) {
      if (b>a) svg(group,"rect",{x:x(a),y:y+9,width:Math.max(.5,x(b)-x(a)),height:11,fill:"var(--"+color+")"});
    }
    group.onclick = () => {
      selected = i;
      for (const g of chart.querySelectorAll("g")) g.setAttribute("aria-pressed",g===group);
      details();
      if (window.innerWidth<=920) $("detail").scrollIntoView({block:"nearest"});
    };
    group.onkeydown = e => {
      if (e.key==="Enter" || e.key===" ") { e.preventDefault(); group.onclick(); }
    };
  });
}
function reorder(keep) {
  const score = {arrival:r=>-r.arrival_ms,ttft,queue,passes:r=>r.overtakes,delta:(r,i)=>r.first_ms-runs[0].requests[i].first_ms}[$("sort").value];
  const rows = run.requests;
  order = rows.map((_,i)=>i).sort((i,j)=>score(rows[j],j)-score(rows[i],i));
  offset = keep ? Math.floor(Math.max(0,order.indexOf(selected))/size)*size : 0;
  if (!keep) selected = order[0];
  $("chartTitle").textContent = "Request timeline · "+run.policy;
  runs.forEach((c,i)=>{
    const tr = $("policies").rows[i];
    tr.classList.toggle("active",c===run);
    tr.querySelector("button").setAttribute("aria-pressed",c===run);
  });
  draw();
  details();
}
function move(direction) {
  offset += direction*size;
  selected = order[offset];
  draw();
  details();
}
$("prev").onclick = ()=>move(-1);
$("next").onclick = ()=>move(1);
$("sort").onchange = ()=>reorder(false);
window.addEventListener("resize",draw);
// Open on the request with the largest first-token delay relative to FIFO.
const delay = i => run.requests[i].first_ms-runs[0].requests[i].first_ms;
run.requests.forEach((_,i)=>{ if (delay(i)>delay(selected)) selected=i; });
reorder(true);
</script>
</html>
"""
