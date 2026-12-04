"""Build the prioritized human-review packet for the 28 Telemed clips."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("UMUD_ROOT", "."))  # root of the original workspace
D03 = ROOT / "results/experiments/D03"
R = D03 / "gpt61_review"
d = pd.read_csv(D03 / "gpt_reviews.csv")

d["fl_gap"] = (d.model_fl - d.consensus_fl_mm).abs()
d["pa_gap"] = (d.model_pa - d.consensus_pa_deg).abs()
d["mt_gap"] = (d.model_mt - d.consensus_mt_mm).abs()
d["low_conf"] = (d[["sol_conf", "terra_conf"]].min(axis=1) < 3).astype(int)
d["disagree"] = (~d.models_agree).astype(int)
d["priority_score"] = d.fl_gap / 5 + d.pa_gap / 1 + d.mt_gap / 0.25 + 2 * d.disagree + d.low_conf
d = d.sort_values("priority_score", ascending=False).reset_index(drop=True)
d["priority"] = np.arange(1, len(d) + 1)

def reason(r):
    bits = []
    if r["fl_gap"] >= 8:
        bits.append(f"FL gap {r['fl_gap']:.1f} mm")
    if r["pa_gap"] >= 2:
        bits.append(f"PA gap {r['pa_gap']:.1f} deg")
    if r["mt_gap"] >= 0.5:
        bits.append(f"MT gap {r['mt_gap']:.1f} mm")
    if r["disagree"]:
        bits.append("models disagree")
    if r["low_conf"]:
        bits.append("low confidence")
    return "; ".join(bits) or "routine check"

d["priority_reason"] = d.apply(reason, axis=1)
sheets, overlays, frames = [], [], []
for clip in d["clip"]:
    c = int(clip)
    sheets.append(str(next((D03 / "clip_contact_sheets").glob(f"clip_{c:02d}_*.png"))))
    overlays.append(str(R / f"clip_{c:02d}_overlay.png"))
    frames.append(str(R / f"clip_{c:02d}_frame.png"))
d["contact_sheet"] = sheets
d["overlay"] = overlays
d["raw_frame"] = frames

cols = ["priority", "clip", "group", "image_id", "contact_sheet", "overlay", "raw_frame",
        "priority_reason", "model_pa", "sol_pa_deg", "terra_pa_deg", "consensus_pa_deg",
        "model_fl", "sol_fl_mm", "terra_fl_mm", "consensus_fl_mm",
        "model_mt", "sol_mt_mm", "terra_mt_mm", "consensus_mt_mm",
        "sol_conf", "terra_conf", "models_agree", "overlay_ok_both"]
out = d[cols].copy()
for t in ["pa", "fl", "mt"]:
    for i in (1, 2, 3):
        out[f"human_{t}_{i}"] = np.nan
for c in ["human_pa_deg", "human_fl_mm", "human_mt_mm", "annotator", "notes"]:
    out[c] = ""
out.to_csv(D03 / "human_review_packet.csv", index=False)

# Simple template in priority order as well
simple = out[["priority", "clip", "group", "image_id", "priority_reason",
              "model_pa", "consensus_pa_deg", "model_fl", "consensus_fl_mm",
              "model_mt", "consensus_mt_mm", "human_pa_deg", "human_fl_mm", "human_mt_mm", "annotator", "notes"]]
simple.to_csv(D03 / "annotation_template_priority.csv", index=False)

print(out[["priority", "clip", "group", "priority_reason", "model_pa", "consensus_pa_deg",
           "model_fl", "consensus_fl_mm", "model_mt", "consensus_mt_mm"]].to_string(index=False))
