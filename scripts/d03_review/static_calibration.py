"""Compare GPT-6.1 reviews with expert labels on the 6 static benchmark images."""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("UMUD_ROOT", "."))  # root of the original workspace
R = ROOT / "results/experiments/D03/gpt61_review/static"
XLSX = next((ROOT / "work/baseline215/dataset/data/external_umud_benchmark/static").rglob("*.xlsx"))
cache = pd.read_csv(ROOT / "work/baseline215/dataset/artifacts/candidates_v3/cache/static__v2.csv").set_index("image_id")
x = pd.read_excel(XLSX, sheet_name="Manual_architecture")
for t in ["PA", "FL", "MT"]:
    x[f"{t}_mean"] = x[[f"R{i}_{t}" for i in range(1, 8)]].mean(axis=1)
x = x.set_index("ImageID")
rows = []
for p in sorted(R.glob("*_sol.json")):
    iid = p.name.replace("_sol.json", "")
    sol = json.loads(p.read_text())
    terra_p = R / f"{iid}_terra.json"
    terra = json.loads(terra_p.read_text()) if terra_p.exists() else None
    truth = x.loc[iid]
    m = cache.loc[iid]
    row = dict(image_id=iid, pa_true=truth.PA_mean, fl_true=truth.FL_mean, mt_true=truth.MT_mean,
               model_pa=m.pa_deg, model_fl=m.fl_mm, model_mt=m.mt_mm,
               sol_pa=sol["pa_deg"], sol_fl=sol["fl_mm"], sol_mt=sol["mt_mm"],
               terra_pa=terra["pa_deg"] if terra else np.nan,
               terra_fl=terra["fl_mm"] if terra else np.nan,
               terra_mt=terra["mt_mm"] if terra else np.nan,
               sol_conf=sol["confidence_1_to_5"], terra_conf=terra["confidence_1_to_5"] if terra else np.nan)
    for tgt in ["pa", "fl", "mt"]:
        row[f"consensus_{tgt}"] = np.nanmean([row[f"sol_{tgt}"], row[f"terra_{tgt}"]])
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/experiments/D03/gpt61_static_calibration.csv", index=False)
print(df.round(2).to_string(index=False))
for name in ["model", "sol", "terra", "consensus"]:
    print("\n", name)
    for t in ["pa", "fl", "mt"]:
        e = df[f"{name}_{t}"].to_numpy(float) - df[f"{t}_true"].to_numpy(float)
        print(f"  {t.upper()} MAE {np.abs(e).mean():.2f} bias {e.mean():+.2f} max {np.abs(e).max():.2f}")
