"""Aggregate GPT-6.1-sol/terra Telemed reviews and build candidate submissions."""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("UMUD_ROOT", "."))  # root of the original workspace
D03 = ROOT / "results/experiments/D03"
R = D03 / "gpt61_review"
CLIPS = pd.read_csv(R / "clips_meta.csv")
BASE = pd.read_csv(D03 / "A_plus_v2.csv").set_index("image_id")
INV = pd.read_csv(D03 / "telemed_clips.csv")
COLS = ["pa_deg", "fl_mm", "mt_mm"]


def load(clip, model):
    p = R / f"clip_{clip:02d}_{model}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def main():
    rows = []
    for _, c in CLIPS.iterrows():
        clip = int(c["clip"])
        s, t = load(clip, "sol"), load(clip, "terra")
        vals = {}
        for k, d in (("sol", s), ("terra", t)):
            for tgt in ("pa_deg", "fl_mm", "mt_mm"):
                vals[f"{k}_{tgt}"] = float(d[tgt]) if d else np.nan
            vals[f"{k}_conf"] = int(d["confidence_1_to_5"]) if d else np.nan
            vals[f"{k}_overlay_ok"] = bool(d["aponeurosis_overlay_ok"]) if d else np.nan
            vals[f"{k}_flags"] = ";".join(d.get("flags", [])) if d else ""
        for tgt in ("pa_deg", "fl_mm", "mt_mm"):
            v = [vals[f"sol_{tgt}"], vals[f"terra_{tgt}"]]
            vals[f"consensus_{tgt}"] = float(np.nanmean(v))
            vals[f"d_{tgt}"] = float(np.nanmax(v) - np.nanmin(v))
        vals.update(clip=clip, image_id=c["image_id"], group=c["group"],
                    model_pa=float(c["model_pa"]), model_fl=float(c["model_fl"]), model_mt=float(c["model_mt"]))
        for tgt in ("pa_deg", "fl_mm", "mt_mm"):
            vals[f"model_minus_consensus_{tgt}"] = vals[f"model_{tgt.split('_')[0]}"] - vals[f"consensus_{tgt}"]
        vals["both_conf_ge3"] = bool(vals["sol_conf"] >= 3 and vals["terra_conf"] >= 3)
        vals["models_agree"] = bool(vals["d_pa_deg"] <= 2.0 and vals["d_fl_mm"] <= 10.0 and vals["d_mt_mm"] <= 1.0)
        vals["overlay_ok_both"] = bool(vals["sol_overlay_ok"] and vals["terra_overlay_ok"])
        rows.append(vals)
    df = pd.DataFrame(rows).sort_values("clip")
    df.to_csv(D03 / "gpt_reviews.csv", index=False)
    print("reviews", len(df), "both models", df.sol_pa_deg.notna().sum(), df.terra_pa_deg.notna().sum())
    print(df[["clip", "group", "model_pa", "sol_pa_deg", "terra_pa_deg", "consensus_pa_deg",
              "model_fl", "sol_fl_mm", "terra_fl_mm", "consensus_fl_mm",
              "model_mt", "consensus_mt_mm", "models_agree", "both_conf_ge3"]].to_string(index=False))

    manual = df.set_index("clip")
    clip_of = INV.set_index("image_id")["clip"]
    tele = clip_of.index
    target = manual.loc[clip_of.loc[tele], ["consensus_pa_deg", "consensus_fl_mm", "consensus_mt_mm"]].to_numpy()
    model = BASE.loc[tele, COLS].to_numpy()
    for name, w in [("gpt_consensus_only", 1.0), ("gpt_blend_50", 0.5), ("gpt_blend_25", 0.25)]:
        out = BASE.copy()
        out.loc[tele, COLS] = w * target + (1 - w) * model
        out.reset_index().to_csv(D03 / f"{name}.csv", index=False)
        print("wrote", name)
    # selective: use consensus only where both models agree, both confident, overlay ok
    sel = BASE.copy()
    use = manual["models_agree"] & manual["both_conf_ge3"] & manual["overlay_ok_both"]
    use = use.reindex(clip_of.loc[tele]).to_numpy()
    vals = model.copy()
    vals[use] = target[use]
    sel.loc[tele, COLS] = vals
    sel.reset_index().to_csv(D03 / "gpt_consensus_selective.csv", index=False)
    print("selective clips", int(use.sum()), "of", len(use))


if __name__ == "__main__":
    main()
