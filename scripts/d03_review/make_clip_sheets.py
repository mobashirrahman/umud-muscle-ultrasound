"""Build the 28 Telemed clip inventory and annotation contact sheets for D03."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(os.environ.get("UMUD_ROOT", "."))  # root of the original workspace
OUT = ROOT / "results/experiments/D03"
SHEETS = OUT / "clip_contact_sheets"
SHEETS.mkdir(parents=True, exist_ok=True)
TEST = ROOT / "work/day1/data/extracted/test_images_v2/test_set_v2"

lay = pd.read_csv(ROOT / "work/baseline215/out/test_layout.csv")
base = pd.read_csv(OUT / "A_plus_v2.csv").set_index("image_id")
s1 = pd.read_csv(ROOT / "work/day1/final_run/submissions/S1_supported_depth.csv").set_index("image_id")
cache = pd.read_csv(ROOT / "work/baseline215/dataset/artifacts/candidates_v3/cache/test__v2.csv").set_index("image_id")

clips = lay[lay["clip"].astype(int) >= 0].copy()
clips["clip"] = clips["clip"].astype(int)
rows = []
for _, r in clips.iterrows():
    iid = r["image_id"]
    rows.append(dict(
        clip=int(r["clip"]), group=r["group"], image_id=iid,
        ncc_prev=r["ncc_prev"],
        pred_pa=float(base.loc[iid, "pa_deg"]), pred_fl=float(base.loc[iid, "fl_mm"]),
        pred_mt=float(base.loc[iid, "mt_mm"]),
        s1_pa=float(s1.loc[iid, "pa_deg"]), s1_fl=float(s1.loc[iid, "fl_mm"]),
        s1_mt=float(s1.loc[iid, "mt_mm"]),
    ))
inv = pd.DataFrame(rows).sort_values(["clip", "image_id"]).reset_index(drop=True)
inv.to_csv(OUT / "telemed_clips.csv", index=False)

template = (inv.groupby(["clip", "group"], as_index=False).first()
            [["clip", "group", "image_id", "pred_pa", "pred_fl", "pred_mt"]]
            .rename(columns={"image_id": "representative_image_id",
                             "pred_pa": "model_pa_deg", "pred_fl": "model_fl_mm", "pred_mt": "model_mt_mm"}))
template["manual_pa_deg"] = np.nan
template["manual_fl_mm"] = np.nan
template["manual_mt_mm"] = np.nan
template["annotator"] = ""
template["notes"] = ""
template.to_csv(OUT / "annotation_template.csv", index=False)

font = ImageFont.load_default()
for clip, g in inv.groupby("clip"):
    grp = g["group"].iloc[0]
    frames = []
    for _, r in g.iterrows():
        iid = r["image_id"]
        im = Image.open(TEST / iid).convert("L")
        im = im.resize((480, int(480 * im.height / im.width)))
        rgb = im.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        if iid in cache.index:
            c = cache.loc[iid]
            def line(prefix, color):
                try:
                    s, b = float(c[f"{prefix}_p1_s"]), float(c[f"{prefix}_p1_b"])
                    x0, x1 = float(c[f"{prefix}_x0"]), float(c[f"{prefix}_x1"])
                    if np.isfinite([s, b, x0, x1]).all():
                        draw.line([(x0, s * x0 + b), (x1, s * x1 + b)], fill=color, width=2)
                except Exception:
                    pass
            line("sup", (255, 160, 0))
            line("deep", (0, 200, 255))
        draw.rectangle([0, 0, rgb.width, 34], fill=(0, 0, 0))
        draw.text((4, 3), f"{iid}  PA {r['pred_pa']:.1f}  FL {r['pred_fl']:.1f}  MT {r['pred_mt']:.1f}",
                  fill=(255, 255, 255), font=font)
        frames.append(rgb)
    sheet = Image.new("RGB", (sum(f.width for f in frames) + 4 * (len(frames) - 1), max(f.height for f in frames)), (255, 255, 255))
    x = 0
    for f in frames:
        sheet.paste(f, (x, 0)); x += f.width + 4
    sheet.save(SHEETS / f"clip_{clip:02d}_{grp}.png")

print("clips", inv["clip"].nunique(), "frames", len(inv))
print(template[["clip", "group", "representative_image_id", "model_pa_deg", "model_fl_mm", "model_mt_mm"]].to_string(index=False))
print("contact sheets", len(list(SHEETS.glob("*.png"))))
