"""Exclude failed geometry heads from the frozen S5 median, before any submissions."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "final_run"
REPORT = ROOT.parents[1] / "results/experiments/D01"
COLS = ["pa_deg", "fl_mm", "mt_mm"]
TAGS = ["test"] + [f"ens_f{k}" for k in range(5)]


def main():
    frozen = json.loads((RUN / "frozen_candidates.json").read_text())
    heads = [pd.read_csv(RUN / f"head_S1_supported_depth_{tag}.csv", float_precision="round_trip")
             for tag in TAGS]
    assert all(h.image_id.tolist() == heads[0].image_id.tolist() for h in heads)
    valid = np.stack([h.ok.map({True: True, False: False, "True": True, "False": False}).to_numpy()
                      for h in heads]).astype(bool)
    assert valid[0].all(), "The public pair must provide valid geometry on all current test images"
    assert valid.any(axis=0).all()
    values = np.stack([h[COLS].to_numpy() for h in heads])
    assert np.isfinite(values).all()
    median = np.nanmedian(np.where(valid[:, :, None], values, np.nan), axis=0)
    single = valid.sum(axis=0) == 1
    assert np.array_equal(median[single], values[0, single])
    mapping = {r["alias"]: r["image_id"] for r in json.loads((RUN / "input_manifest.json").read_text())}
    frame = pd.DataFrame(median, columns=COLS).round(3)
    frame.insert(0, "image_id", heads[0].image_id.map(mapping))
    frame = frame.sort_values("image_id").reset_index(drop=True)
    assert len(frame) == 309 and frame.image_id.is_unique
    path = RUN / "submissions/S5_robust_model_median.csv"
    control = REPORT / "unsubmitted_unconditional_median.csv"
    shutil.copy2(path, control)
    old = pd.read_csv(path).set_index("image_id")[COLS]
    frame.to_csv(path, index=False)
    record = next(r for r in frozen if r["name"] == "S5_robust_model_median")
    record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    record["params"]["valid_heads_only"] = True
    record["summaries"] = frame[COLS].describe().to_dict()
    counts = np.bincount(valid.sum(axis=0), minlength=7)
    audit = dict(valid_head_count_histogram={str(i): int(n) for i, n in enumerate(counts)},
                 rows_with_only_public_pair=int(single.sum()), public_pair_valid_on_all309=True,
                 single_valid_head_reproduced_exactly=True,
                 changed_rows=int((old - frame.set_index("image_id")[COLS]).abs().any(axis=1).sum()),
                 unconditional_median_control_sha256=hashlib.sha256(control.read_bytes()).hexdigest(),
                 final_sha256=record["sha256"], leaderboard_scores_used=False)
    assert len({r["sha256"] for r in frozen}) == 5
    (RUN / "frozen_candidates.json").write_text(json.dumps(frozen, indent=2))
    checks = json.loads((RUN / "validation.json").read_text())
    checks["valid_head_median"] = audit
    (RUN / "validation.json").write_text(json.dumps(checks, indent=2))
    (REPORT / "median_validity_audit.json").write_text(json.dumps(audit, indent=2))
    print("VALID_HEAD_MEDIAN_FROZEN", audit, flush=True)


if __name__ == "__main__":
    main()
