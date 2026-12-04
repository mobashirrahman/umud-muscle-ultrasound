"""Generate five frozen UMUD candidates from raw images and public U-Net checkpoints.

Adapted from prvsiyan's public UMUD geometry notebook, with source attribution
recorded in provenance.json. No human test labels or leaderboard feedback are used.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch

COLS = ["pa_deg", "fl_mm", "mt_mm"]
TAGS = ["test"] + [f"ens_f{k}" for k in range(5)]
BASE = dict(mt_mode="centre_minus_half", fl_mode="extend_centre", fl_factor=0.9,
            pa_at=0.9, tex_w=0.5, fl_sin_w=0.25)
VARIANTS = {
    "S1_supported_depth": dict(square=False, apo_thr=0.5, pa_mode="depth_fit", fusion="mean"),
    "S2_square_pixels": dict(square=True, apo_thr=0.5, pa_mode="depth_fit", fusion="mean"),
    "S3_apo_threshold060": dict(square=False, apo_thr=0.6, pa_mode="depth_fit", fusion="mean"),
    "S4_observed_deep_angle": dict(square=False, apo_thr=0.5, pa_mode="deep_half", fusion="mean"),
    "S5_robust_model_median": dict(square=False, apo_thr=0.5, pa_mode="depth_fit", fusion="median",
                                    valid_heads_only=True),
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def input_manifest(files):
    """Use file contents and actual image format, never names, for internal identities."""
    rows = []
    for path in files:
        path = Path(path)
        with Image.open(path) as im:
            fmt, size = im.format, im.size
        sha = digest(path)
        ext = ".png" if fmt == "PNG" else ".tif"
        rows.append(dict(image_id=path.name, path=str(path.resolve()), sha256=sha,
                         alias="IMG_" + sha + ext, width=size[0], height=size[1]))
    return sorted(rows, key=lambda row: row["sha256"])


def prepare_inputs(files, root):
    manifest = input_manifest(files)
    aliases = root / "data" / "test_set_v2"
    aliases.mkdir(parents=True, exist_ok=True)
    for previous in aliases.iterdir():
        assert previous.is_symlink(), "Input workspace must contain only generated symbolic links"
        previous.unlink()
    for row in manifest:
        target = aliases / row["alias"]
        if not target.exists():
            target.symlink_to(row["path"])
    return manifest


def geometry_checks(geometry):
    """Check physical coordinates, inner-edge MT and support-bounded regression."""
    p = np.zeros((160, 240), np.float32)
    p[25:31, 5:235] = 1
    p[105:111, 5:235] = 1
    apo = geometry.aponeuroses(p, 0.25, 0.25)
    assert apo is not None
    mt = geometry.muscle_thickness(*apo, "inner_vertical", (0.2, 0.5, 0.8))
    assert abs(mt - 18.5) < 1e-5, mt
    s = np.column_stack([np.linspace(0.2, 0.6, 9), 20 + 10 * np.linspace(0.2, 0.6, 9),
                         np.ones(9) * 8, np.ones(9) * 60])
    assert abs(geometry.pa_depth_fit(s, 0.9) - 25.2) < 1e-7
    assert geometry.pa_depth_fit(s[:4], 0.9) is None
    line = np.array([0.0, 0.0, 20.0])
    crossing = geometry._intersect(20, 10, 45, line)
    assert np.allclose(crossing, [30, 20])
    return dict(vertical_inner_mt_mm=mt, bounded_depth_fit_pa=25.2, line_intersection=True)


def verify_models(root, input_root):
    """Verify published fold hashes before safe weights-only loading."""
    from umud.checkpoint_hashes import EXPECTED
    mf = next(input_root.rglob("manifest.json"), None)
    candidates = []
    for f in input_root.rglob("manifest.json"):
        try:
            d = json.loads(f.read_text())
            if isinstance(d, dict) and "checkpoints" in d:
                candidates.append((f, d))
        except (ValueError, OSError):
            pass
    # A local download may retain both the standalone and archive-extracted copy.
    candidates = list({json.dumps(d, sort_keys=True): (p, d) for p, d in candidates}.values())
    assert len(candidates) == 1, "Expected exactly one distinct public five-fold manifest"
    mf, manifest = candidates[0]
    ensemble = next(input_root.rglob("apo_r34_f0.pt")).parent
    pair = next(input_root.rglob("apo_resnet34_384x576_f0.pt")).parent
    for name, source in (("checkpoints", pair), ("checkpoints_ens", ensemble)):
        link = root / name
        if not link.exists():
            link.symlink_to(source)
    models = []
    expected = {Path(x["file"]).name: x["sha256"] for x in manifest["checkpoints"]}
    for directory in (pair, ensemble):
        for p in sorted(directory.glob("*.pt")):
            sha = digest(p)
            assert sha == EXPECTED[p.name], "Checkpoint differs from the pinned submitted model: " + p.name
            if p.name in expected:
                assert sha == expected[p.name], "Published checkpoint hash mismatch: " + p.name
            models.append(dict(file=p.name, sha256=sha, bytes=p.stat().st_size,
                               checked_against_published_manifest=p.name in expected))
    assert len(models) == 12
    (root / "model_provenance.json").write_text(json.dumps(dict(models=models, training=manifest), indent=2))
    return models


def validate(frame, names):
    assert frame.columns.tolist() == ["image_id"] + COLS
    assert len(frame) == len(names)
    assert frame.image_id.is_unique and set(frame.image_id) == set(names)
    assert np.isfinite(frame[COLS].to_numpy()).all()
    for col, (lo, hi) in zip(COLS, ((5, 45), (30, 200), (10, 50))):
        assert frame[col].between(lo, hi).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--root", default="/kaggle/working")
    parser.add_argument("--image-dir", help="Optional arbitrary directory of new images, with any filenames")
    parser.add_argument("--expected-rows", type=int, help="Optional competition-specific coverage assertion")
    parser.add_argument("--maps-cache", help="Reuse our own verified, content-keyed raw network maps")
    parser.add_argument("--retain-cache", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    started = time.time()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    cv2.setNumThreads(2)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        raise RuntimeError("Private Kaggle GPU was requested; refusing accidental multi-hour CPU inference")
    input_root = Path(args.input_root)
    test_dir = Path(args.image_dir) if args.image_dir else next(input_root.rglob("test_set_v2"))
    files = [p for p in test_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".tif", ".tiff"}]
    assert files, "No ultrasound images found"
    assert len({p.name for p in files}) == len(files), "Input identifiers must be unique"
    if args.expected_rows is not None:
        assert len(files) == args.expected_rows
    manifest = prepare_inputs(files, root)
    (root / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
    models = verify_models(root, input_root)
    from umud import geometry, make_sub, ruler_fix, scale, seg, texture
    # RapidOCR 1.2.3 does not expose ONNX thread controls. Wrap its options factory
    # without changing third-party package files or numerical model settings.
    import rapidocr_onnxruntime.utils as ocr_utils
    original_options = ocr_utils.SessionOptions

    def bounded_ocr_options():
        options = original_options()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        return options

    ocr_utils.SessionOptions = bounded_ocr_options
    make_sub.ROOT = scale.ROOT = seg.ROOT = root
    seg.CKPT, seg.CKPT_ENS, seg.CACHE = root / "checkpoints", root / "checkpoints_ens", root / "cache"
    # The group vector belongs to this invocation; probability maps are content-addressed.
    runs_file = root / "cache" / "video_runs.npy"
    if runs_file.exists():
        runs_file.unlink()
    if args.maps_cache:
        source_cache = Path(args.maps_cache).resolve()
        cache_provenance = json.loads((source_cache / "provenance.json").read_text())
        assert cache_provenance["model_hashes"] == {r["file"]: r["sha256"] for r in models}
        for source in source_cache.rglob("*.npz"):
            target = seg.CACHE / source.relative_to(source_cache)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.hardlink_to(source)
    ruler_fix.install(scale)
    checks = dict(synthetic_geometry=geometry_checks(geometry))
    print("INPUTS", len(files), "MODELS", len(models), "GPU", torch.cuda.get_device_name(), flush=True)

    internal = sorted((root / "data" / "test_set_v2").iterdir())
    # Check OCR and ruler calibration before the expensive network pass.
    raw_scales = scale.test_scales(internal, refresh=True)
    assert np.isfinite(raw_scales[["sx", "sy"]].to_numpy()).all(), "Unresolved ruler calibration"
    assert (raw_scales[["sx", "sy"]] > 0).all().all()
    raw_scales.to_csv(root / "ruler_audit.csv", index=False)
    print("CALIBRATION_COMPLETE", raw_scales.groupby("layout").size().to_dict(), flush=True)
    # One inference pass per model pair. All variants reuse these image-derived maps.
    # Six float32 map pairs occupy about 3.3 GB for 309 frames, within the 6 GB CPU budget.
    # Keeping the exact float16-round-tripped maps avoids repeated decompression per variant.
    maps_cache = {}
    for tag in TAGS:
        maps = seg.cached_maps(internal, tag)
        maps_cache[tag] = maps
        gc.collect()
        torch.cuda.empty_cache()
        print("MAPS_COMPLETE", tag, round(time.time() - started, 1), flush=True)
    seg.cached_maps = lambda files, tag: maps_cache[tag]

    original_scale = scale.test_scales

    # Texture is independent of the PA aggregation mode; retain exact repeated results.
    original_texture = texture.texture_angle
    texture_cache = {}

    def cached_texture(gray, sx, sy, apo, *extra, **kw):
        h = hashlib.sha256(gray.tobytes())
        for band in apo:
            for k in ("bot", "top", "c"):
                h.update(np.asarray(band["fit"][k]).tobytes())
        key = (h.hexdigest(), float(sx), float(sy), str(extra), str(kw))
        if key not in texture_cache:
            texture_cache[key] = original_texture(gray, sx, sy, apo, *extra, **kw)
        return texture_cache[key]

    texture.texture_angle = cached_texture
    heads_cache = {}
    outdir = root / "submissions"
    outdir.mkdir(exist_ok=True)
    frozen = []
    for name, spec in VARIANTS.items():
        sc = raw_scales.copy()
        if spec["square"]:
            sc["sx"] = sc["sy"]
            sc["aspect"] = 1.0
        scale.test_scales = lambda files, refresh=False: sc.copy()
        key = (spec["square"], spec["apo_thr"], spec["pa_mode"])
        if key not in heads_cache:
            params = dict(BASE, apo_thr=spec["apo_thr"], pa_mode=spec["pa_mode"])
            heads = []
            for tag in TAGS:
                head = make_sub.build(params, maps_tag=tag)
                assert head.image_id.tolist() == [p.name for p in internal]
                head.to_csv(root / f"head_{name}_{tag}.csv", index=False)
                heads.append(head)
                print("MEASURED", name, tag, "fallbacks", int((~head.ok).sum()), flush=True)
            heads_cache[key] = heads
        heads = heads_cache[key]
        values = np.stack([h[COLS].to_numpy() for h in heads])
        reference = 0.5 * values[0] + 0.5 * values[1:].mean(0)
        if spec["fusion"] == "median":
            valid = np.stack([h.ok.to_numpy(dtype=bool) for h in heads])
            median = np.nanmedian(np.where(valid[:, :, None], values, np.nan), axis=0)
            fused = np.where(valid.any(axis=0)[:, None], median, reference)
        else:
            fused = reference
        by_alias = dict(zip([p.name for p in internal], fused))
        frame = pd.DataFrame([by_alias[r["alias"]] for r in manifest], columns=COLS).round(3)
        frame.insert(0, "image_id", [r["image_id"] for r in manifest])
        frame = frame.sort_values("image_id").reset_index(drop=True)
        validate(frame, [p.name for p in files])
        output = outdir / (name + ".csv")
        frame.to_csv(output, index=False)
        frozen.append(dict(name=name, file=str(output), sha256=digest(output), params=spec,
                           rows=len(frame), summaries=frame[COLS].describe().to_dict(),
                           fallback_counts=[int((~h.ok).sum()) for h in heads]))
        print("CANDIDATE_COMPLETE", name, digest(output), flush=True)
    scale.test_scales = original_scale
    if args.expected_rows == 309:
        assert len({r["sha256"] for r in frozen}) == 5, "Duplicate candidate files"

    # Full-dataset preprocessing is invariant to arbitrary new names and reversed traversal.
    renamed = root / "renamed_inputs"
    renamed.mkdir(exist_ok=True)
    remap = {}
    for i, p in enumerate(reversed(files)):
        alias = renamed / (f"opaque_{i:04d}" + p.suffix)
        alias.symlink_to(p.resolve())
        remap[alias.name] = p.name
    again = input_manifest(list(reversed(sorted(renamed.iterdir()))))
    assert [r["sha256"] for r in again] == [r["sha256"] for r in manifest]
    assert [r["alias"] for r in again] == [r["alias"] for r in manifest]
    assert sorted((r["sha256"], remap[r["image_id"]]) for r in again) == sorted(
        (r["sha256"], r["image_id"]) for r in manifest)
    checks["full_dataset_content_order_and_alias_invariance"] = True

    # Recompute raw network outputs without cache for one representative of each pixel layout.
    reps = {}
    for row in manifest:
        key = (row["width"], row["height"], Path(row["alias"]).suffix)
        reps.setdefault(key, row)
    sets = seg._model_sets("test")
    errors = []
    for row in reps.values():
        p = next(q for q in renamed.iterdir() if remap[q.name] == row["image_id"])
        a, f, shape = seg._infer(sets, "test", p)
        z = np.load(root / "cache" / "test" / (row["alias"] + ".npz"), allow_pickle=False)
        errors.append(max(float(np.max(np.abs(a.astype(np.float16) - z["apo"]))),
                          float(np.max(np.abs(f.astype(np.float16) - z["fasc"])))))
    assert max(errors) <= 0.001, errors
    checks["renamed_raw_image_inference"] = dict(layouts=len(reps), max_probability_difference=max(errors))
    del sets
    checks["seconds"] = time.time() - started
    checks["raw_image_inference_executed"] = True
    checks["raw_map_cache_source"] = args.maps_cache
    checks["lumify_calibration"] = "Repeated major/minor tick spacing, all recognized Lumify images"
    checks["test_labels_used"] = False
    checks["leaderboard_scores_seen_before_freeze"] = False
    (root / "validation.json").write_text(json.dumps(checks, indent=2))
    (root / "frozen_candidates.json").write_text(json.dumps(frozen, indent=2))
    versions = {n: importlib.metadata.version(n) for n in
                ("torch", "numpy", "pandas", "segmentation-models-pytorch", "rapidocr-onnxruntime")}
    (root / "environment.json").write_text(json.dumps(versions, indent=2))
    # Keep measured heads, manifests and CSVs. Raw images and bulky caches need not be exported.
    for p in renamed.iterdir():
        p.unlink()
    renamed.rmdir()
    if not args.retain_cache:
        shutil.rmtree(root / "cache")
    print("ALL_FIVE_FROZEN_AND_VALIDATED", round(time.time() - started, 1), flush=True)


if __name__ == "__main__":
    main()
