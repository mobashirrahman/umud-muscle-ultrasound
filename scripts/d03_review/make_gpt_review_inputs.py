"""Generate full-resolution overlays, raw frames, and prompts for GPT-6.1 review."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(os.environ.get("UMUD_ROOT", "."))  # root of the original workspace
D03 = ROOT / "results/experiments/D03"
OUT = D03 / "gpt61_review"
OUT.mkdir(parents=True, exist_ok=True)
TEST = ROOT / "work/day1/data/extracted/test_images_v2/test_set_v2"

inv = pd.read_csv(D03 / "telemed_clips.csv")
lay = pd.read_csv(ROOT / "work/baseline215/out/test_layout.csv").set_index("image_id")
cache = pd.read_csv(ROOT / "work/baseline215/dataset/artifacts/candidates_v3/cache/test__v2.csv").set_index("image_id")
font = ImageFont.load_default()

prompt = """You are an expert musculoskeletal ultrasound annotator reviewing one Telemed ArtUS clip from the UMUD challenge.

The attached full-resolution overlay shows the representative frame with the current 0.215 model's superficial aponeurosis (thick orange) and deep aponeurosis (thick cyan), plus the three MT columns (white). The raw frame is attached separately.

Clip {clip} | image {iid} | group {group} | pixel scale {px:.1f} px/cm.
Model prior: PA {pa:.2f} deg, FL {fl:.2f} mm, MT {mt:.2f} mm.

Measure the clip independently, following the organizer protocol:
- PA: angle between 3 visible fascicles and the deep aponeurosis at the fascicle insertion; average 3 measurements.
- FL: distance along the fascicle between the superficial and deep aponeuroses, extrapolating in a straight line if the fascicle leaves the frame; average 3 fascicles.
- MT: vertical distance between the inner edges of the superficial and deep aponeuroses at 25%, 50% and 75% of the shared width; average 3 positions.

The model prior is only a reference; do not simply repeat it. Flag any visible aponeurosis-line error. Use the burned-in scale where visible. Return JSON only matching the attached schema; no markdown or prose outside the JSON.
"""

rows = []
for clip, g in inv.groupby("clip"):
    g = g.sort_values("image_id")
    r = g.iloc[0]
    iid = r["image_id"]
    c = cache.loc[iid]
    raw = Image.open(TEST / iid).convert("RGB")
    W, H = raw.size
    canvas = Image.new("RGB", (W, H + 30), (0, 0, 0))
    canvas.paste(raw, (0, 30))
    draw = ImageDraw.Draw(canvas)

    for prefix, color, label in [("sup", (255, 140, 0), "SUPERFICIAL"), ("deep", (0, 255, 255), "DEEP")]:
        s, b = float(c[f"{prefix}_p1_s"]), float(c[f"{prefix}_p1_b"])
        x0, x1 = float(c[f"{prefix}_x0"]), float(c[f"{prefix}_x1"])
        draw.line([(x0, s * x0 + b + 30), (x1, s * x1 + b + 30)], fill=color, width=5)
        draw.text((x0 + 4, s * x0 + b + 12), label, fill=color, font=font)
    lo, hi = float(c["s_lo"]), float(c["s_hi"])
    for q in (0.25, 0.5, 0.75):
        x = lo + q * (hi - lo)
        y0 = float(c["sup_p1_s"]) * x + float(c["sup_p1_b"]) + 30
        y1 = float(c["deep_p1_s"]) * x + float(c["deep_p1_b"]) + 30
        draw.line([(x, y0), (x, y1)], fill=(255, 255, 255), width=2)
    draw.text((6, 6), f"clip {clip:02d} | {iid} | PA {r['pred_pa']:.2f} FL {r['pred_fl']:.2f} MT {r['pred_mt']:.2f} | {lay.loc[iid,'px_per_cm']:.1f} px/cm",
              fill=(255, 255, 255), font=font)

    canvas.save(OUT / f"clip_{clip:02d}_overlay.png")
    raw.save(OUT / f"clip_{clip:02d}_frame.png")
    (OUT / f"clip_{clip:02d}_prompt.txt").write_text(prompt.format(
        clip=clip, iid=iid, group=r["group"], px=float(lay.loc[iid, "px_per_cm"]),
        pa=float(r["pred_pa"]), fl=float(r["pred_fl"]), mt=float(r["pred_mt"])))
    rows.append(dict(clip=int(clip), image_id=iid, group=r["group"],
                     px_per_cm=float(lay.loc[iid, "px_per_cm"]),
                     model_pa=float(r["pred_pa"]), model_fl=float(r["pred_fl"]), model_mt=float(r["pred_mt"])))

pd.DataFrame(rows).to_csv(OUT / "clips_meta.csv", index=False)
print("wrote", len(rows), "clip packages to", OUT)
