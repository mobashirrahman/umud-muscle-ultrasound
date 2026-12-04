"""Extract geometry references from expert red overlays, keeping raw inputs separate.

References are labelled expert-line-derived. No model prediction is used to choose,
fit or accept an annotation. Strict registration and reconstruction checks abstain
on ambiguous drawings; every abstention is retained in the audit manifest.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment


def red_mask(row):
    annotated = np.asarray(Image.open(row["annotated"]).convert("RGB")).astype(np.int16)
    raw = np.asarray(Image.open(row["raw"]).convert("RGB")).astype(np.int16)
    canvas = np.zeros_like(annotated)
    dx = row["dx"]
    canvas[:, dx:dx + raw.shape[1]] = raw
    return ((annotated[:, :, 0] > 150) & (annotated[:, :, 0] - annotated[:, :, 1] > 50)
            & (annotated[:, :, 0] - annotated[:, :, 2] > 50)
            & (np.abs(annotated - canvas).max(axis=2) > 10))


def column_runs(mask):
    result = []
    for x in range(mask.shape[1]):
        ys = np.flatnonzero(mask[:, x])
        runs = np.split(ys, np.flatnonzero(np.diff(ys) > 1)[0:] + 1) if len(ys) else []
        result.append(np.array([r.mean() for r in runs]))
    return result


def line_fit(x, y):
    line = np.polyfit(x, y, 1)
    for _ in range(3):
        residual = np.abs(y - np.polyval(line, x))
        keep = residual < 1.5
        if keep.sum() < 10:
            raise ValueError("Insufficient straight-line support")
        line = np.polyfit(x[keep], y[keep], 1)
    return line


def trace_paths(columns, upper, deep, selected):
    seed = selected[len(selected) // 2]
    initial = columns[seed][1:-1]
    paths = [[(float(seed), float(y))] for y in initial]
    for direction in (-1, 1):
        history = [[(float(seed), float(y))] for y in initial]
        gaps = np.zeros(3, dtype=int)
        for x in range(seed + direction, -1 if direction < 0 else len(columns), direction):
            values = columns[x]
            values = values[(values > np.polyval(upper, x) + 2.5) & (values < np.polyval(deep, x) - 2.5)]
            predicted = []
            active = []
            for i, track in enumerate(history):
                if gaps[i] > 15:
                    continue
                recent = np.asarray(track[-20:])
                slope = np.polyfit(recent[:, 0], recent[:, 1], 1)[0] if len(recent) > 5 else 0.0
                predicted.append(recent[-1, 1] + slope * (x - recent[-1, 0]))
                active.append(i)
            gaps += 1
            if len(values) == 0 or not active:
                continue
            costs = np.abs(np.asarray(predicted)[:, None] - values[None])
            ii, jj = linear_sum_assignment(costs)
            for ai, j in zip(ii, jj):
                if costs[ai, j] > 4.0:
                    continue
                i = active[ai]
                point = (float(x), float(values[j]))
                history[i].append(point)
                paths[i].append(point)
                gaps[i] = 0
    return [np.asarray(sorted(points)) for points in paths]


def terminal_line(points, from_end):
    points = points[::-1] if from_end else points
    chosen = None
    for count in range(30, len(points) + 1, 5):
        part = points[:count]
        if np.ptp(part[:, 0]) < 25:
            continue
        fit = np.polyfit(part[:, 0], part[:, 1], 1)
        residual = np.abs(part[:, 1] - np.polyval(fit, part[:, 0]))
        if np.quantile(residual, .95) > 1.0:
            break
        chosen = fit, part
    if chosen is None:
        raise ValueError("No reliable terminal fascicle tangent")
    return chosen


def intersection(a, b):
    if abs(a[0] - b[0]) < .02:
        raise ValueError("Nearly parallel annotation lines")
    x = (b[1] - a[1]) / (a[0] - b[0])
    return np.array([x, np.polyval(a, x)])


def decode(row):
    if row["registration_match"] < .995:
        raise ValueError("Raw/annotated registration failed")
    mask = red_mask(row)
    columns = column_runs(mask)
    selected = np.array([x for x, values in enumerate(columns) if len(values) == 5])
    if len(selected) < 30 or np.ptp(selected) < 40:
        raise ValueError("No unambiguous five-line region")
    upper = line_fit(selected, np.array([columns[x][0] for x in selected]))
    deep = line_fit(selected, np.array([columns[x][-1] for x in selected]))
    for line, index in ((upper, 0), (deep, -1)):
        residual = np.abs(np.array([columns[x][index] for x in selected]) - np.polyval(line, selected))
        if np.quantile(residual, .95) > 1.8:
            raise ValueError("Ambiguous or non-straight aponeurosis annotation")
    paths = trace_paths(columns, upper, deep, selected)
    references = []
    for path in paths:
        if len(path) < 80:
            raise ValueError("Insufficient fascicle support")
        ends = path[[0, -1]]
        gaps = np.abs(ends[:, 1] - np.polyval(deep, ends[:, 0]))
        from_end = bool(gaps[1] < gaps[0])
        if gaps[int(from_end)] > 7:
            raise ValueError("Fascicle did not reach the deep aponeurosis")
        other = ends[0 if from_end else 1]
        if abs(other[1] - np.polyval(upper, other[0])) > 7:
            raise ValueError("Fascicle did not reach the upper aponeurosis")
        terminal, support = terminal_line(path, from_end)
        initial, _ = terminal_line(path, not from_end)
        endpoint_deep = intersection(terminal, deep)
        endpoint_upper = intersection(initial, upper)
        if min(endpoint_deep[0], endpoint_upper[0]) < -5 or max(endpoint_deep[0], endpoint_upper[0]) > mask.shape[1] + 5:
            raise ValueError("Annotation extrapolation leaves the supplied canvas")
        pa = abs(np.degrees(np.arctan(terminal[0])) - np.degrees(np.arctan(deep[0])))
        if not 2 < pa < 60:
            raise ValueError("Unsupported annotation angle")
        simple = cv2.approxPolyDP(path.astype(np.float32)[:, None], 1.0, False)[:, 0]
        endpoints = (endpoint_upper, endpoint_deep) if from_end else (endpoint_deep, endpoint_upper)
        polyline = np.vstack([endpoints[0], simple, endpoints[1]])
        length = np.linalg.norm(np.diff(polyline, axis=0), axis=1).sum()
        references.append(dict(pa_deg=float(pa), fl_px=float(length), terminal_support_px=float(np.ptp(support[:, 0])),
                               terminal_slope=float(terminal[0]), vertices=simple.tolist()))
    reconstruction = np.zeros_like(mask, dtype=np.uint8)
    for line in (upper, deep):
        x = np.arange(mask.shape[1])
        y = np.rint(np.polyval(line, x)).astype(int)
        keep = (y >= 0) & (y < mask.shape[0])
        reconstruction[y[keep], x[keep]] = 1
    for path in paths:
        cv2.polylines(reconstruction, [np.rint(path).astype(np.int32)], False, 1, 1)
    distance = cv2.distanceTransform(1 - reconstruction, cv2.DIST_L2, 3)
    recall = float((distance[mask] <= 2.5).mean())
    if recall < .95:
        raise ValueError("Reconstructed lines do not explain the expert overlay")
    return dict(pa_deg=float(np.mean([r["pa_deg"] for r in references])),
                fl_px=float(np.mean([r["fl_px"] for r in references])),
                pa_reference_kind="expert_line_derived_deep_tangent",
                fl_reference_kind="expert_line_derived_traced_length_pixels",
                upper=upper.tolist(), deep=deep.tolist(), fascicles=references,
                annotation_pixels=int(mask.sum()), five_line_columns=len(selected), overlay_recall=recall)


def main():
    cv2.setNumThreads(2)
    inventory = json.loads(Path("work/day2/annotation_inventory.json").read_text())
    audit = []
    for row in inventory:
        try:
            result = decode(row)
            audit.append(dict(row, reference_status="supported", **result))
        except (ValueError, np.linalg.LinAlgError) as error:
            audit.append(dict(row, reference_status="unsupported", reason=str(error)))
    out = Path("work/day2/expert_line_references.json")
    out.write_text(json.dumps(audit, indent=2))
    from collections import Counter
    good = [r for r in audit if r["reference_status"] == "supported"]
    print("decoded", len(good), "of", len(audit), "subjects", len({(r['cohort'], r['subject_id']) for r in good}),
          "failures", dict(Counter(r.get("reason") for r in audit if r["reference_status"] != "supported")), flush=True)


if __name__ == "__main__":
    main()
