"""Create a beginner schematic and a real annotated example for the human review."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(os.environ.get("UMUD_ROOT", "."))  # root of the original workspace
D03 = ROOT / "results/experiments/D03"
OUT = D03 / "annotation_figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- schematic ----------
fig, ax = plt.subplots(figsize=(12, 7))
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
ax.add_patch(Rectangle((4, 5), 92, 50, facecolor="#111827", edgecolor="none"))
ax.plot([4, 96], [45, 45], color="white", lw=6)
ax.plot([4, 96], [13, 13], color="white", lw=6)
for x0 in [8, 28, 48, 68]:
    ax.plot([x0, x0 + 24], [45, 13], color="#d1d5db", lw=2)
# PA arc at the deep insertion of the first fascicle
ax.add_patch(Arc((32, 13), 18, 18, theta1=0, theta2=53, color="#f59e0b", lw=3))
ax.annotate("PA", xy=(39, 18), color="#f59e0b", fontsize=16, fontweight="bold")
ax.annotate("pennation angle\n(fascicle vs deep aponeurosis)", xy=(48, 25), color="#f59e0b", fontsize=11)
# FL along the first fascicle
ax.add_patch(FancyArrowPatch((8, 45), (32, 13), arrowstyle="<->", color="#10b981", lw=3, mutation_scale=18))
ax.annotate("FL", xy=(13, 24), color="#10b981", fontsize=16, fontweight="bold")
ax.annotate("fascicle length\nalong the fascicle; extrapolate if it leaves the frame", xy=(2, 3.5), color="#10b981", fontsize=10)
# MT columns
for x in [25, 50, 75]:
    ax.add_patch(FancyArrowPatch((x, 13), (x, 45), arrowstyle="<->", color="#38bdf8", lw=2, mutation_scale=14))
ax.annotate("MT", xy=(76, 28), color="#38bdf8", fontsize=16, fontweight="bold")
ax.annotate("muscle thickness\nvertical distance between inner edges\nat 25 / 50 / 75% of width", xy=(60, 48.5), color="#38bdf8", fontsize=10)
ax.annotate("superficial aponeurosis (inner edge)", xy=(46, 47), color="white", fontsize=10)
ax.annotate("deep aponeurosis (inner edge)", xy=(46, 9.5), color="white", fontsize=10)
ax.annotate("fascicles", xy=(70, 38), color="#d1d5db", fontsize=12)
ax.annotate("B-mode ultrasound: bright lines = fascia/aponeurosis and fascicles; dark = muscle", xy=(4, 57), color="#111827", fontsize=11)
plt.tight_layout()
fig.savefig(OUT / "measurement_schematic.png", dpi=160, facecolor="white")
plt.close(fig)

# ---------- real example: clip 4 ----------
inv = pd.read_csv(D03 / "telemed_clips.csv")
cache = pd.read_csv(ROOT / "work/baseline215/dataset/artifacts/candidates_v3/cache/test__v2.csv").set_index("image_id")
lay = pd.read_csv(ROOT / "work/baseline215/out/test_layout.csv").set_index("image_id")
r = inv[inv["clip"] == 4].iloc[0]
iid = r["image_id"]
im = np.array(Image.open(ROOT / "work/day1/data/extracted/test_images_v2/test_set_v2" / iid).convert("L"))
c = cache.loc[iid]
H, W = im.shape
fig, ax = plt.subplots(figsize=(12, 7))
ax.imshow(im, cmap="gray")
# aponeuroses
for pre, col, lab in [("sup", "#fb923c", "superficial"), ("deep", "#22d3ee", "deep")]:
    s, b = float(c[f"{pre}_p1_s"]), float(c[f"{pre}_p1_b"])
    x0, x1 = float(c[f"{pre}_x0"]), float(c[f"{pre}_x1"])
    ax.plot([x0, x1], [s * x0 + b, s * x1 + b], color=col, lw=3, label=lab)
# MT columns
lo, hi = float(c["s_lo"]), float(c["s_hi"])
for q in (0.25, 0.5, 0.75):
    x = lo + q * (hi - lo)
    y0 = float(c["sup_p1_s"]) * x + float(c["sup_p1_b"])
    y1 = float(c["deep_p1_s"]) * x + float(c["deep_p1_b"])
    ax.annotate("", xy=(x, y0), xytext=(x, y1), arrowprops=dict(arrowstyle="<->", color="#38bdf8", lw=2))
# illustrative fascicle at the model PA, drawn from the deep line upward
pa = np.radians(float(r["pred_pa"]))
deep_s = float(c["deep_p1_s"])
x_deep = 0.55 * W
y_deep = deep_s * x_deep + float(c["deep_p1_b"])
# screen coordinates: y grows downward; a fascicle rising to the right has negative slope
dx = 420.0
dy = -dx * np.tan(pa)
ax.plot([x_deep, x_deep + dx], [y_deep, y_deep + dy], color="#facc15", lw=2.5, label="example fascicle")
ax.annotate("PA", xy=(x_deep + 55, y_deep - 25), color="#facc15", fontsize=16, fontweight="bold")
ax.annotate("", xy=(x_deep, y_deep), xytext=(x_deep + 120, y_deep), arrowprops=dict(arrowstyle="->", color="#facc15", lw=1.5))
ax.annotate("FL", xy=(x_deep + dx * 0.55, y_deep + dy * 0.55), color="#facc15", fontsize=14, fontweight="bold")
ax.set_title(f"Example clip {int(r['clip']):02d} · {iid} · model PA {r['pred_pa']:.2f}°, FL {r['pred_fl']:.1f} mm, MT {r['pred_mt']:.1f} mm", fontsize=11)
ax.legend(loc="lower right", fontsize=8, framealpha=0.8)
ax.axis("off")
plt.tight_layout()
fig.savefig(OUT / "real_example_clip04.png", dpi=160, facecolor="white")
plt.close(fig)
print("wrote", OUT)
