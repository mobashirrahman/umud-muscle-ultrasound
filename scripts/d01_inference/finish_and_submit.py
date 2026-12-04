"""Wait for D01 inference, independently validate all five frozen files, then submit once each."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "results" / "experiments" / "D01"
COMPETITION = "umud-challenge-muscle-architecture-in-ultrasound-data"
COLS = ["pa_deg", "fl_mm", "mt_mm"]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str))
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_metric():
    path = PROJECT / "work/day1/sources/paulritsche__umud-score/source.py"
    spec = importlib.util.spec_from_file_location("official_umud_metric", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.score


def validate_outputs(folder):
    validation = json.loads((folder / "validation.json").read_text())
    assert validation["raw_image_inference_executed"]
    assert validation["full_dataset_content_order_and_alias_invariance"]
    assert validation["renamed_raw_image_inference"]["max_probability_difference"] <= 0.001
    assert validation["test_labels_used"] is False
    assert validation["leaderboard_scores_seen_before_freeze"] is False
    assert validation["valid_head_median"]["public_pair_valid_on_all309"]
    assert validation["valid_head_median"]["single_valid_head_reproduced_exactly"]
    frozen = json.loads((folder / "frozen_candidates.json").read_text())
    assert len(frozen) == 5
    assert len({r["sha256"] for r in frozen}) == 5
    assert next(r for r in frozen if r["name"] == "S5_robust_model_median")["params"]["valid_heads_only"]
    test = PROJECT / "work/day1/data/extracted/test_images_v2/test_set_v2"
    expected = {p.name for p in test.iterdir() if p.suffix.lower() in {".tif", ".png", ".tiff"}}
    assert len(expected) == 309
    metric = official_metric()
    frames = []
    for item in frozen:
        path = folder / "submissions" / (item["name"] + ".csv")
        assert path.is_file() and sha(path) == item["sha256"]
        frame = pd.read_csv(path)
        assert frame.columns.tolist() == ["image_id"] + COLS
        assert len(frame) == 309 and frame.image_id.is_unique
        assert set(frame.image_id) == expected
        assert np.isfinite(frame[COLS].to_numpy()).all()
        for col, (lo, hi) in zip(COLS, ((5, 45), (30, 200), (10, 50))):
            assert frame[col].between(lo, hi).all()
        # This checks official parser/alignment only. It is not a validation accuracy score.
        assert metric(frame.copy(), frame.copy(), "image_id") == 0
        assert metric(frame.copy(), frame.sample(frac=1, random_state=42), "image_id") == 0
        item["local_file"] = str(path)
        frames.append(frame.set_index("image_id")[COLS].sort_index())
    differences = []
    for i in range(5):
        for j in range(i + 1, 5):
            d = (frames[i] - frames[j]).abs()
            differences.append(dict(a=frozen[i]["name"], b=frozen[j]["name"],
                                    mean_absolute_prediction_difference=d.mean().to_dict(),
                                    different_rows=int((d > 0).any(axis=1).sum())))
    save(OUT / "independent_validation.json", dict(rows=309, candidates=5, exact_coverage=True,
         finite=True, published_metric_format_and_alignment=True,
         score_is_not_clean_cv=True, pairwise_differences=differences, runtime_checks=validation))
    save(OUT / "frozen_candidates.json", frozen)
    return frozen


def today_submissions(api):
    rows = api.competition_submissions(COMPETITION, page_size=100) or []
    today = datetime.now(timezone.utc).date()
    return [r for r in rows if r.date.date() == today]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", help="Execute the user's five authorized submissions")
    parser.add_argument("--version", default="2")
    parser.add_argument("--local-folder", help="Use completed raw-image inference on an authorized bioxx GPU")
    args = parser.parse_args()
    api = KaggleApi()
    api.authenticate()
    metadata = json.loads((PROJECT / "work/day1/kernel/kernel-metadata.json").read_text())
    kernel = metadata["id"] + "/" + args.version
    if args.local_folder:
        folder = Path(args.local_folder).resolve()
    else:
        deadline = time.monotonic() + 5 * 3600
        while True:
            response = api.kernels_status(kernel).to_dict()
            save(OUT / "latest_kernel_status.json", dict(checked_at=datetime.now(timezone.utc), **response))
            status = str(response["status"]).upper()
            print(datetime.now(timezone.utc).isoformat(), "KERNEL", status, flush=True)
            if status in {"COMPLETE", "COMPLETED", "ERROR", "CANCELLED", "CANCELED"}:
                break
            assert time.monotonic() < deadline, "Inference exceeded monitor deadline"
            time.sleep(55)
        folder = OUT / "kaggle_output"
        # Exclude raw images and checkpoint symlinks; retain every measured head and manifest.
        api.kernels_output(kernel, str(folder), file_pattern=r"(?:\.csv|\.json|\.py)$", quiet=True)
        assert status in {"COMPLETE", "COMPLETED"}, "Inference failed: inspect downloaded kernel log"
    frozen = validate_outputs(folder)
    print("ALL_FIVE_INDEPENDENTLY_VALIDATED", flush=True)
    if not args.submit:
        return
    assert datetime.now(timezone.utc).date().isoformat() == "2026-11-12", "Do not consume another day's slots"
    ledger_path = OUT / "submission_ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    for candidate in frozen:
        description = "D01 " + candidate["name"] + " sha256=" + candidate["sha256"][:16]
        current = today_submissions(api)
        matched = [r for r in current if r.description == description]
        if matched:
            print("ALREADY_SUBMITTED", candidate["name"], matched[0].ref, flush=True)
            if not any(r.get("submission_id") == matched[0].ref for r in ledger):
                ledger.append(dict(name=candidate["name"], sha256=candidate["sha256"],
                                   submission_id=matched[0].ref, description=description, recovered_from_api=True))
                save(ledger_path, ledger)
            continue
        assert len(current) < 5, "Daily submission slots exhausted"
        assert sha(Path(candidate["local_file"])) == candidate["sha256"]
        pending = dict(name=candidate["name"], sha256=candidate["sha256"], description=description,
                       request_started_at=datetime.now(timezone.utc).isoformat())
        save(OUT / "submission_in_flight.json", pending)
        result = api.competition_submit(candidate["local_file"], description, COMPETITION, quiet=True)
        assert result.ref, "Submission response did not include a reference"
        record = dict(pending, submission_id=result.ref, response_message=result.message,
                      submitted_at=datetime.now(timezone.utc).isoformat())
        ledger.append(record)
        save(ledger_path, ledger)
        print("SUBMITTED", candidate["name"], result.ref, flush=True)
        time.sleep(3)
    wanted = {r["submission_id"] for r in ledger}
    assert len(wanted) == 5
    stop = time.monotonic() + 3600
    while True:
        rows = api.competition_submissions(COMPETITION, page_size=100) or []
        results = [r.to_dict() for r in rows if r.ref in wanted]
        save(OUT / "submission_results.json", results)
        print("SCORES", [{k: r.get(k) for k in ("ref", "status", "publicScore", "errorDescription")}
                         for r in results], flush=True)
        # The SDK omits enum fields at their default value, which is PENDING here.
        finished = len(results) == 5 and all(str(r.get("status", "PENDING")).upper() not in
                                            {"PENDING", "SUBMITTING", "RUNNING"} for r in results)
        if finished:
            assert all(str(r.get("status", "")).upper() == "COMPLETE" for r in results), "A submission failed"
            print("ALL_FIVE_SCORED", flush=True)
            return
        assert time.monotonic() < stop, "Score polling deadline exceeded"
        time.sleep(45)


if __name__ == "__main__":
    main()
