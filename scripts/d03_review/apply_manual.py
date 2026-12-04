"""Apply clip-level manual annotations to the 0.215 submission.

Fill results/experiments/D03/annotation_template.csv, then run this script.
It writes three candidates: manual-only, 50/50, and 75/25 manual/model blends
for the 140 Telemed clip frames. Non-Telemed rows are unchanged.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("UMUD_ROOT", "."))  # root of the original workspace
D03 = ROOT / "results/experiments/D03"
BASE = D03 / "A_plus_v2.csv"
INV = D03 / "telemed_clips.csv"
TEMPLATE = D03 / "annotation_template.csv"
COLS = ["pa_deg", "fl_mm", "mt_mm"]


def main():
    base = pd.read_csv(BASE).set_index("image_id")
    inv = pd.read_csv(INV)
    ann = pd.read_csv(TEMPLATE)
    for c in ["manual_pa_deg", "manual_fl_mm", "manual_mt_mm"]:
        assert c in ann.columns, c
        assert ann[c].notna().all(), f"Missing manual values in {c}"
    assert len(ann) == 28 and ann.clip.is_unique

    manual = ann.set_index("clip")[["manual_pa_deg", "manual_fl_mm", "manual_mt_mm"]]
    manual.columns = COLS
    clip_of = inv.set_index("image_id")["clip"]
    tele = clip_of.index

    out = base.copy()
    model = base.loc[tele, COLS].copy()
    target = manual.loc[clip_of.loc[tele]].to_numpy()
    assert np.isfinite(target).all()

    for name, w in [("manual_only", 1.0), ("manual_blend_50", 0.5), ("manual_blend_75", 0.75)]:
        vals = w * target + (1 - w) * model.to_numpy()
        frame = pd.DataFrame(vals, columns=COLS, index=tele)
        out.loc[tele, COLS] = frame
        path = D03 / f"{name}.csv"
        out.reset_index().to_csv(path, index=False)
        print(name, path, "changed", len(tele), "rows")


if __name__ == "__main__":
    main()
