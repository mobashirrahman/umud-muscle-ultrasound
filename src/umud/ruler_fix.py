"""Decode Lumify scale from repeated ruler ticks, including partially cropped rulers.

The major/minor tick unit convention follows AmbrosM's public UMUD decoder.
This replaces visible-span / acquisition-depth calibration for every Lumify image.
"""
from pathlib import Path

import cv2
import numpy as np


def ticks(profile):
    on = profile > max(float(profile.max()) * 0.5, 40)
    starts = np.flatnonzero(np.diff(np.r_[False, on, False].astype(np.int8)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[False, on, False].astype(np.int8)) == -1)
    positions = (starts + ends - 1) / 2
    positions = positions[(ends - starts) <= 6]
    keep = []
    for position in positions:
        if not keep or position - keep[-1] >= 12:
            keep.append(position)
    return np.asarray(keep)


def repeated_spacing(positions, minimum):
    if len(positions) < minimum:
        raise ValueError("Insufficient ruler ticks")
    gaps = np.diff(positions)
    spacing = float(np.median(gaps))
    multiples = np.clip(np.rint(gaps / spacing), 1, 5)
    consistent = np.abs(gaps / spacing - multiples) < 0.06
    quality = float(consistent.mean())
    if spacing < 12 or quality < 0.75:
        raise ValueError("Inconsistent ruler spacing")
    return float(np.median(gaps[consistent] / multiples[consistent])), quality


def lumify_scale(gray):
    """Return vertical pixels/mm with explicit consistency diagnostics."""
    minor, major = ticks(gray[:, 6]), ticks(gray[:, 9])
    small, qsmall = repeated_spacing(minor, 4)
    large, qlarge = repeated_spacing(major, 2)
    ratio = large / small
    relation = min((1, 2, 5), key=lambda value: abs(value - ratio))
    if abs(ratio / relation - 1) > 0.08:
        raise ValueError("Major/minor ruler relationship is inconsistent")
    per_cm = small if relation == 5 else large
    diagnostics = dict(minor_spacing_px=small, major_spacing_px=large,
                       major_minor_ratio=ratio, tick_relationship=relation,
                       minor_tick_count=len(minor), major_tick_count=len(major),
                       spacing_quality=min(qsmall, qlarge))
    return per_cm / 10, diagnostics


def is_lumify(gray):
    """Recognize the black side panel and repeated left ruler independently of filenames."""
    h, w = gray.shape
    if h < 500 or w < 800 or np.mean(gray[:, 30:180]) >= 15:
        return False
    try:
        lumify_scale(gray)
        return True
    except ValueError:
        return False


def install(scale):
    """Apply the same calibration rule to every recognized Lumify image."""
    old_layout, old_scales = scale.layout, scale.test_scales

    def content_layout(path, gray):
        if is_lumify(gray):
            return "lumify"
        # Other layouts already use shape and side-panel pixels; ignore the input suffix.
        return old_layout(Path("ultrasound.tif"), gray)

    def corrected_scales(files, refresh=False):
        df = old_scales(files, refresh=refresh)
        paths = {Path(p).name: Path(p) for p in files}
        for i in df.index[df.layout == "lumify"]:
            gray = cv2.imread(str(paths[df.loc[i, "image_id"]]), cv2.IMREAD_GRAYSCALE)
            sy, diagnostic = lumify_scale(gray)
            df.loc[i, "source_span_sy"] = df.loc[i, "sy"]
            df.loc[i, "sy"] = sy
            df.loc[i, "sx"] = sy * df.loc[i, "aspect"]
            df.loc[i, "scale_method"] = "repeated_major_minor_ticks"
            for key, value in diagnostic.items():
                df.loc[i, key] = value
        df.to_csv(scale.ROOT / "cache" / "scale_test.csv", index=False)
        return df

    scale.layout = content_layout
    scale.test_scales = corrected_scales
