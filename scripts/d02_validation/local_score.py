"""Score local reference predictions with the unchanged official UMUD metric.

This reproduces the metric formula, not Kaggle's hidden labels or public split.
Use measured reference labels and declare their provenance explicitly.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from official_metric import score as official_score

TARGETS = ["pa_deg", "fl_mm", "mt_mm"]
TOLERANCES = np.array([6.0, 12.0, 3.0])


def align(truth, predictions):
    for label, frame in (("references", truth), ("predictions", predictions)):
        missing = {"image_id", *TARGETS} - set(frame.columns)
        if missing:
            raise ValueError(f"Missing {label} columns: {sorted(missing)}")
        if frame.image_id.isna().any() or frame.image_id.duplicated().any():
            raise ValueError(f"Nonunique or missing {label} identifiers")
        if not np.isfinite(frame[TARGETS].apply(pd.to_numeric, errors="coerce").to_numpy()).all():
            raise ValueError(f"Nonfinite or nonnumeric {label} values")
    if set(truth.image_id) != set(predictions.image_id):
        raise ValueError("Reference and prediction identifier sets differ; missing/extra rows are forbidden")
    truth = truth.sort_values("image_id").reset_index(drop=True)
    predictions = predictions.set_index("image_id").loc[truth.image_id].reset_index()
    return truth, predictions


def array_score(truth, predictions):
    """Fast algebraically identical metric for search; parity-tested against official code."""
    errors = np.abs(np.asarray(predictions) - np.asarray(truth))
    return float(np.mean(errors.mean(axis=0) / TOLERANCES)
                 + 1e-6 * np.mean(np.median(errors, axis=0) / TOLERANCES)
                 + 1e-9 * np.mean(np.sqrt((errors ** 2).mean(axis=0)) / TOLERANCES))


def paired_bootstrap(truth, candidate, baseline, groups, resamples=2000, seed=0):
    groups = np.asarray(groups).astype(str)
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == group) for group in unique]
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples)
    for k in range(resamples):
        indices = np.concatenate([members[i] for i in rng.integers(len(unique), size=len(unique))])
        differences[k] = array_score(truth[indices], candidate[indices]) - array_score(truth[indices], baseline[indices])
    return dict(difference=array_score(truth, candidate) - array_score(truth, baseline),
                interval95=np.percentile(differences, [2.5, 97.5]).tolist(),
                groups=len(unique), resamples=resamples, seed=seed,
                interpretation="Candidate minus baseline; negative favors candidate")


def evaluate(truth, predictions, baseline=None, group_col="group_id", resamples=2000, reference_kind="unspecified"):
    truth, predictions = align(truth, predictions)
    y, p = truth[TARGETS].to_numpy(float), predictions[TARGETS].to_numpy(float)
    errors = p - y
    value = official_score(truth.copy(), predictions.copy(), "image_id")
    if not np.isclose(value, array_score(y, p), atol=1e-12, rtol=1e-12):
        raise AssertionError("Fast metric disagrees with the official implementation")
    result = dict(local_umud_score=value, reference_kind=reference_kind, rows=len(truth),
                  kaggle_score_equivalence="Formula only; hidden labels/split are unavailable",
                  components={name: dict(mae=float(np.abs(errors[:, j]).mean()),
                                         medae=float(np.median(np.abs(errors[:, j]))),
                                         rmse=float(np.sqrt((errors[:, j] ** 2).mean())),
                                         bias=float(errors[:, j].mean()), tolerance=float(TOLERANCES[j]))
                              for j, name in enumerate(TARGETS)})
    if baseline is not None:
        _, b = align(truth, baseline)
        groups = truth[group_col].to_numpy() if group_col in truth else truth.image_id.to_numpy()
        if pd.isna(groups).any():
            raise ValueError("Missing bootstrap group identifiers")
        result["baseline_score"] = official_score(truth.copy(), b.copy(), "image_id")
        result["paired_group_bootstrap"] = paired_bootstrap(y, p, b[TARGETS].to_numpy(float), groups, resamples)
        result["resampling_unit"] = group_col if group_col in truth else "image; subject independence not established"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--group-col", default="group_id")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--reference-kind", required=True,
                        choices=["expert_measured", "expert_line_derived_proxy", "synthetic", "unspecified"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(pd.read_csv(args.truth), pd.read_csv(args.predictions),
                      pd.read_csv(args.baseline) if args.baseline else None,
                      args.group_col, args.bootstrap, args.reference_kind)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
