"""Cache raw-image inference and sufficient PA statistics for the frozen D02 search."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "work/day1"))
from driver import verify_models
from umud import geometry, make_sub, seg, texture
from umud.checkpoint_hashes import EXPECTED

ROOT = PROJECT / "work/day2"
TAGS = ["test"] + [f"ens_f{k}" for k in range(5)]
COLS = ["pa_deg", "fl_mm", "mt_mm"]
BASE_GEOMETRY = dict(mt_mode="centre_minus_half", fl_mode="extend_centre", fl_factor=.9,
                     pa_at=.9, apo_thr=.5, pa_mode="depth_fit")


def load_images():
    frame = pd.read_csv(ROOT / "data/images.csv", float_precision="round_trip").fillna("")
    return frame.sort_values("sha256").reset_index(drop=True)


def map_paths(tag):
    provenance = json.loads((PROJECT / "work/day1/raw_maps/provenance.json").read_text())
    assert provenance["model_hashes"] == EXPECTED
    old = {}
    for p in (PROJECT / "work/day1/raw_maps" / tag).glob("*.npz"):
        sha = p.name[4:68]
        assert len(sha) == 64
        old[sha] = p
    return old


def runtime():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def cache_maps():
    runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("Raw inference needs an authorized idle GPU; cached-statistic search is CPU only")
    images = load_images()
    models = verify_models(ROOT, PROJECT / "work/day1/assets")
    seg.CKPT, seg.CKPT_ENS = ROOT / "checkpoints", ROOT / "checkpoints_ens"
    started = time.time()
    for tag in TAGS:
        existing = map_paths(tag)
        target = ROOT / "maps" / tag
        target.mkdir(parents=True, exist_ok=True)
        sets = None
        computed, reused = 0, 0
        for _, row in images.iterrows():
            out = target / (row.sha256 + ".npz")
            if not out.exists() and row.sha256 in existing:
                out.hardlink_to(existing[row.sha256])
                reused += 1
            if not out.exists():
                if sets is None:
                    sets = seg._model_sets(tag)
                actual = hashlib.sha256(Path(row.path).read_bytes()).hexdigest()
                assert actual == row.sha256, "Image changed after the split/provenance freeze"
                apo, fasc, shape = seg._infer(sets, tag, Path(row.path))
                np.savez_compressed(out, apo=apo.astype(np.float16), fasc=fasc.astype(np.float16), shape=np.array(shape))
                computed += 1
                if computed % 50 == 0:
                    print("INFERRED", tag, computed, "elapsed", round(time.time() - started, 1), flush=True)
        del sets
        gc.collect()
        torch.cuda.empty_cache()
        print("MAPS_COMPLETE", tag, "new", computed, "reused", reused, flush=True)
    (ROOT / "maps/provenance.json").write_text(json.dumps(dict(models=models,
        images_sha256=images.sha256.tolist(), seconds=time.time() - started, raw_annotation_images_used=False), indent=2))


def cache_features():
    runtime()
    images = load_images()
    groups = {}
    for source, subset in images.groupby("source", sort=True):
        runs = make_sub.video_runs([Path(p) for p in subset.path])
        for image_id, run in zip(subset.image_id, runs):
            groups[image_id] = source + "_" + str(run)
    # Do not let inference pools bridge labelled development and audit subjects.
    for group in set(groups.values()):
        subset = images[images.image_id.map(groups) == group]
        splits = set(subset.split) - {"unlabelled", "quarantine"}
        assert not ({"development", "audit"} <= splits), "Pixel pool crosses validation subjects"
    bundle = dict(images=images.to_dict("records"), groups=groups, heads={}, geometry=BASE_GEOMETRY,
                  models_sha256=EXPECTED, searched_parameters=["pa_at", "tex_w", "q_high"])
    started = time.time()
    for tag in TAGS:
        records = []
        for i, row in images.iterrows():
            path = ROOT / "maps" / tag / (row.sha256 + ".npz")
            with np.load(path, allow_pickle=False) as z:
                apo, fasc = z["apo"].astype(np.float32), z["fasc"].astype(np.float32)
                h0, w0 = z["shape"]
            h, w = apo.shape
            sx, sy = float(row.sx), float(row.sy)
            m = geometry.measure(apo, fasc, mx=(w0 / w) / sx, my=(h0 / h) / sy, **BASE_GEOMETRY)
            bands = m.pop("apo", None)
            pa_tex = None
            if bands is not None:
                value = texture.texture_angle(seg.read_gray(row.path), sx, sy, bands)[1]
                pa_tex = float(value) if np.isfinite(value) else None
            records.append(dict(image_id=row.image_id, group=groups[row.image_id],
                                pa=float(m["pa_deg"]), fl=float(m["fl_mm"]), mt=float(m["mt_mm"]),
                                ok=bool(m["ok"]), segments=m["segs"].tolist(), texture=pa_tex))
            if (i + 1) % 100 == 0:
                print("FEATURES", tag, i + 1, "of", len(images), flush=True)
        bundle["heads"][tag] = records
        print("FEATURES_COMPLETE", tag, "fallbacks", sum(not r["ok"] for r in records), flush=True)
    bundle["seconds"] = time.time() - started
    out = ROOT / "features.json"
    out.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False))
    print("FEATURE_BUNDLE_FROZEN", hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)


def fit_pa(segments, at, q_high):
    s = np.asarray(segments, dtype=float).reshape(-1, 4)
    if len(s) < 5 or np.ptp(s[:, 0]) < .2:
        return None
    lo, hi = np.percentile(s[:, 0], [20, 100 * q_high])
    x = float(np.clip(at, lo, hi))
    return float(np.polyval(np.polyfit(s[:, 0], s[:, 1], 1, w=np.sqrt(s[:, 2])), x))


def head_pa(records, params):
    pa = []
    pools = {}
    for i, row in enumerate(records):
        s = np.asarray(row["segments"], dtype=float).reshape(-1, 4)
        fitted = fit_pa(s, params["pa_at"], params["q_high"])
        fallback = geometry._wmedian(s[:, 1], s[:, 2]) if len(s) else 15.0
        pa.append(fitted if fitted is not None else fallback)
        pools.setdefault(row["group"], []).append(i)
    pa = np.array(pa)
    for indices in pools.values():
        segments = np.concatenate([np.asarray(records[i]["segments"]).reshape(-1, 4) for i in indices])
        fitted = fit_pa(segments, params["pa_at"], params["q_high"])
        if fitted is not None:
            pa[indices] = fitted
        tex = [records[i]["texture"] for i in indices if records[i]["texture"] is not None]
        if tex:
            pa[indices] = (1 - params["tex_w"]) * pa[indices] + params["tex_w"] * np.median(tex)
    return np.clip(pa, 5, 45)


def predict(bundle, params, baseline=None):
    arrays = []
    for tag in TAGS:
        records = bundle["heads"][tag]
        pa = head_pa(records, params)
        mt = np.array([r["mt"] for r in records])
        fl = .75 * np.array([r["fl"] for r in records]) + .25 * mt / np.sin(np.radians(pa))
        arrays.append(np.column_stack([pa, np.clip(fl, 30, 200), np.clip(mt, 10, 50)]))
    values = .5 * arrays[0] + .5 * np.mean(arrays[1:], axis=0)
    frame = pd.DataFrame(values, columns=COLS)
    frame.insert(0, "image_id", [r["image_id"] for r in bundle["images"]])
    if baseline is not None:
        fixed = baseline.set_index("image_id").loc[frame.image_id]
        frame[["fl_mm", "mt_mm"]] = fixed[["fl_mm", "mt_mm"]].to_numpy()
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["maps", "features"])
    args = parser.parse_args()
    cache_maps() if args.stage == "maps" else cache_features()


if __name__ == "__main__":
    main()
