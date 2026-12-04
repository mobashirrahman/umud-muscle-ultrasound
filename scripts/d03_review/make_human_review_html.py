"""Build a self-contained local HTML review page for the 28 Telemed clips."""
import os
import html
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("UMUD_ROOT", "."))  # root of the original workspace
D03 = ROOT / "results/experiments/D03"
R = D03 / "gpt61_review"
d = pd.read_csv(D03 / "human_review_packet.csv").sort_values("priority")

rows = []
for _, r in d.iterrows():
    clip = int(r["clip"])
    sheet = f"clip_contact_sheets/clip_{clip:02d}_{r['group']}.png"
    overlay = f"gpt61_review/clip_{clip:02d}_overlay.png"
    frame = f"gpt61_review/clip_{clip:02d}_frame.png"
    inputs = ""
    for t, lo, hi, step in [("pa", 5, 45, 0.1), ("fl", 30, 200, 0.5), ("mt", 10, 50, 0.1)]:
        vals = "".join(
            f'<input type="number" class="v" data-clip="{clip}" data-t="{t}" data-i="{i}" '
            f'min="{lo}" max="{hi}" step="{step}" placeholder="{i}">' for i in (1, 2, 3))
        inputs += f'<div class="measure"><label>{t.upper()}</label>{vals}<span class="mean" id="mean_{t}_{clip}">—</span></div>'
    open_attr = " open" if r["priority"] <= 10 else ""
    rows.append(f"""
<details class="clip" data-priority="{int(r['priority'])}" data-group="{html.escape(str(r['group']))}" data-image-id="{html.escape(str(r['image_id']))}"{open_attr}>
  <summary><b>#{int(r['priority'])} · clip {clip:02d}</b> · {html.escape(str(r['group']))} · {html.escape(str(r['image_id']))}
    <span class="reason">{html.escape(str(r['priority_reason']))}</span></summary>
  <div class="grid">
    <div><div class="cap">5-frame contact sheet (model lines)</div><img src="{sheet}" loading="lazy"></div>
    <div><div class="cap">Full-resolution overlay</div><img src="{overlay}" loading="lazy">
      <div class="cap"><a href="{frame}" target="_blank">open raw frame</a></div></div>
  </div>
  <table class="vals">
    <tr><th></th><th>PA</th><th>FL</th><th>MT</th></tr>
    <tr><td>0.215 model</td><td>{r['model_pa']:.2f}</td><td>{r['model_fl']:.2f}</td><td>{r['model_mt']:.2f}</td></tr>
    <tr><td>GPT-sol</td><td>{r['sol_pa_deg']:.2f}</td><td>{r['sol_fl_mm']:.2f}</td><td>{r['sol_mt_mm']:.2f}</td></tr>
    <tr><td>GPT-terra</td><td>{r['terra_pa_deg']:.2f}</td><td>{r['terra_fl_mm']:.2f}</td><td>{r['terra_mt_mm']:.2f}</td></tr>
    <tr><td>consensus</td><td>{r['consensus_pa_deg']:.2f}</td><td>{r['consensus_fl_mm']:.2f}</td><td>{r['consensus_mt_mm']:.2f}</td></tr>
  </table>
  {inputs}
  <label class="notes">Notes <input type="text" class="note" data-clip="{clip}" placeholder="unreadable, fascicle leaves frame, low confidence..."></label>
</details>""")

page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>UMUD Telemed human review</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:20px;background:#f6f7f9;color:#111}}
h1{{font-size:20px}} .intro{{max-width:1000px;line-height:1.45}}
details.clip{{background:#fff;border:1px solid #ddd;border-radius:10px;margin:12px 0;padding:10px 14px}}
summary{{cursor:pointer;font-size:15px}} .reason{{color:#b45309;font-weight:600;margin-left:8px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:10px 0}}
.grid img{{width:100%;border:1px solid #ccc;border-radius:6px}} .cap{{font-size:12px;color:#555;margin:4px 0}}
table.vals{{border-collapse:collapse;font-size:13px;margin:8px 0}} table.vals td,table.vals th{{border:1px solid #ddd;padding:3px 8px;text-align:right}}
table.vals td:first-child,table.vals th:first-child{{text-align:left}}
.measure{{display:flex;align-items:center;gap:8px;margin:6px 0;font-size:13px}}
.measure label{{width:34px;font-weight:700}} .measure input{{width:70px;padding:3px}}
.mean{{font-weight:700;color:#047857;min-width:60px}}
.notes{{display:block;margin-top:8px;font-size:13px}} .notes input{{width:70%;padding:4px}}
button{{position:sticky;top:12px;float:right;background:#047857;color:#fff;border:0;border-radius:8px;padding:10px 16px;font-size:14px;cursor:pointer}}
</style></head><body>
<button onclick="exportCSV()">Download completed CSV</button>
<h1>UMUD Telemed human review — 28 clips</h1>
<div class="intro">
<p>Measure the representative frame of each clip. The five frames are near-identical. PA: three measurements against the deep aponeurosis. FL: three fascicles, extrapolating straight if the fascicle leaves the frame. MT: vertical inner-edge distance at 25/50/75% of the shared width. The hidden labels are the mean of two raters, each with three values, so three repeats per target is correct.</p>
<p><a href="HUMAN_REVIEW_GUIDE.md"><b>Detailed beginner guide</b></a> · <a href="annotation_figures/measurement_schematic.png">measurement schematic</a> · <a href="annotation_figures/real_example_clip04.png">real annotated example</a></p>
<p><img src="annotation_figures/measurement_schematic.png" style="max-width:100%;border:1px solid #ccc;border-radius:8px"></p>
<p>Use the 0.215 model and GPT values as references, not truth. The orange line is the superficial aponeurosis; cyan is the deep aponeurosis; white lines are the three MT columns. Values are saved in your browser as you type. When done, click <b>Download completed CSV</b> and send me the file (or save it as <code>results/experiments/D03/human_review_completed.csv</code>).</p>
</div>
{''.join(rows)}
<script>
const KEY='umud-human-review-v1';
function save(){{const o={{}};document.querySelectorAll('input.v,input.note').forEach(x=>{{o[x.dataset.clip+'|'+x.dataset.t+'|'+x.dataset.i+'|'+(x.dataset.t?'v':'n')]=x.value}});localStorage.setItem(KEY,JSON.stringify(o));}}
function load(){{try{{const o=JSON.parse(localStorage.getItem(KEY)||'{{}}');document.querySelectorAll('input.v,input.note').forEach(x=>{{const k=x.dataset.clip+'|'+x.dataset.t+'|'+x.dataset.i+'|'+(x.dataset.t?'v':'n');if(o[k]!==undefined)x.value=o[k]}})}}catch(e){{}}}}
document.addEventListener('input',e=>{{if(e.target.matches('input.v')){{updateMean(e.target.dataset.clip,e.target.dataset.t)}}save()}});
function updateMean(clip,t){{const a=[1,2,3].map(i=>parseFloat(document.querySelector(`input.v[data-clip="${{clip}}"][data-t="${{t}}"][data-i="${{i}}"]`).value)).filter(x=>!isNaN(x));document.getElementById(`mean_${{t}}_${{clip}}`).textContent=a.length?((a.reduce((x,y)=>x+y,0)/a.length).toFixed(t==='fl'?1:2)):'—';}}
function exportCSV(){{const rows=[['priority','clip','group','image_id','human_pa_1','human_pa_2','human_pa_3','human_pa_deg','human_fl_1','human_fl_2','human_fl_3','human_fl_mm','human_mt_1','human_mt_2','human_mt_3','human_mt_mm','notes']];
const clips=[...document.querySelectorAll('details.clip')];
clips.forEach(d=>{{const s=d.querySelector('summary').innerText;const m=s.match(/clip (\\d+)/);const clip=m?m[1]:'';const row=[d.dataset.priority||'',clip,d.dataset.group||'',d.dataset.imageId||''];
const get=(t,i)=>{{const x=d.querySelector(`input.v[data-t="${{t}}"][data-i="${{i}}"]`);return x&&x.value?x.value:''}};
['pa','fl','mt'].forEach(t=>{{const a=[1,2,3].map(i=>parseFloat(get(t,i))).filter(x=>!isNaN(x));for(let i=1;i<=3;i++)row.push(get(t,i));row.push(a.length?(a.reduce((x,y)=>x+y,0)/a.length).toFixed(t==='fl'?1:2):'')}});
const n=d.querySelector('input.note');row.push(n?n.value:'');rows.push(row)}});
const csv=rows.map(r=>r.map(x=>'"'+String(x).replace(/"/g,'""')+'"').join(',')).join('\\r\\n');
const blob=new Blob([csv],{{type:'text/csv'}});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='human_review_completed.csv';a.click();}}
load();document.querySelectorAll('input.v').forEach(x=>updateMean(x.dataset.clip,x.dataset.t));
</script></body></html>"""

(D03 / "human_review.html").write_text(page)
print("wrote", D03 / "human_review.html", len(page))
