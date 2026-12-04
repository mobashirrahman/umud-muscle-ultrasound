"""Run the D01 pipeline on the 35 expert-labelled benchmark images.

The benchmark images have no visible rulers; their pixel scale is published in
the OSF metadata. Patch scale.test_scales with those known values.
"""
import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "work/day1"))
import driver
from umud import scale

meta = pd.read_csv(PROJECT / "work/day2/data/images.csv")
static = meta[meta.source == "static35"].set_index("sha256")["px_per_cm"].to_dict()


def known_scales(files, refresh=False):
    rows = []
    for f in files:
        name = Path(f).name
        sha = name[4:-4]
        px = float(static[sha])
        rows.append(dict(image_id=name, sx=px, sy=px, aspect=1.0, layout="benchmark"))
    return pd.DataFrame(rows)


scale.test_scales = known_scales
sys.argv = [
    "driver.py",
    "--input-root", str(PROJECT / "work/day1/assets"),
    "--image-dir", str(PROJECT / "work/day1/benchmark/extracted/benchmark_dataset_architecture_v0.1.0"),
    "--root", str(PROJECT / "work/day1/benchmark_run"),
    "--expected-rows", "35",
    "--retain-cache",
]
driver.main()
