"""Render the README figures (light and dark variants) from the files in results/.

Usage:  python scripts/make_figures.py          # writes docs/figures/*_{light,dark}.png
Needs:  numpy, pandas, matplotlib
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Validated two-slot categorical palette (blue / orange), stepped separately per mode.
THEMES = {
    "light": dict(surface="#ffffff", ink="#0b0b0b", ink2="#52514e", muted="#8a8984",
                  grid="#e6e5e1", c1="#2a78d6", c2="#eb6834", neutral="#b9b8b2"),
    "dark": dict(surface="#0d1117", ink="#f0efec", ink2="#c3c2b7", muted="#8f8e88",
                 grid="#2a2d33", c1="#3987e5", c2="#d95926", neutral="#5b5e66"),
}

FAMILY_LABEL = {
    "telemed_artus": "Telemed ArtUs",
    "siemens_juniper": "Siemens Juniper",
    "philips_lumify": "Philips Lumify",
    "legacy_512": "Legacy archive",
    "legacy_853": "Legacy archive",
}
TAU = {"pa_deg": 6.0, "fl_mm": 12.0, "mt_mm": 3.0}
NAMES = {"pa_deg": "Pennation angle (°)", "fl_mm": "Fascicle length (mm)", "mt_mm": "Muscle thickness (mm)"}


def style(t):
    plt.rcParams.update({
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"], "text.color": t["ink"],
        "axes.labelcolor": t["ink2"], "axes.edgecolor": t["grid"],
        "xtick.color": t["ink2"], "ytick.color": t["ink2"],
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False,
        "font.family": "DejaVu Sans",
    })


def save(fig, name, mode):
    fig.savefig(OUT / f"{name}_{mode}.png", dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def fig_leaderboard(t, mode):
    lb = pd.read_csv(RES / "public_leaderboard_final.csv")
    day1 = pd.read_csv(RES / "public_leaderboard_2026-11-14_1324.csv")
    n = len(lb)
    us = lb[lb.is_us == 1].iloc[0]
    us1 = day1[day1.is_us == 1].iloc[0]
    top3 = lb.loc[lb["rank"] == 3, "score"].item()
    xmax = 0.60
    s = lb.score[lb.score <= xmax]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    bins = np.arange(0.14, xmax + 0.0101, 0.01)
    ax.hist(s, bins=bins, color=t["neutral"], edgecolor=t["surface"], linewidth=1.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    ymax = ax.get_ylim()[1]
    for x, lab, col, va in [
        (top3, f"Top-3 cutoff\n{top3:.3f}", t["ink2"], 0.95),
        (us1.score, f"Day 1, own pipeline\n{us1.score:.3f} · rank {int(us1['rank'])}/{len(day1)}", t["c1"], 0.95),
        (us.score, f"Final\n{us.score:.3f} · rank {int(us['rank'])}/{n}", t["c2"], 0.70),
    ]:
        ax.axvline(x, color=col, linewidth=2)
        ax.text(x + 0.004, ymax * va, lab, color=t["ink"], fontsize=10, va="top")
    ax.set_xlim(0.14, xmax + 0.01)
    ax.set_xlabel("Public leaderboard score (normalised MAE, lower is better)")
    ax.set_ylabel("Teams")
    ax.set_title(f"Where we finished among {n} teams (public leaderboard)")
    ax.text(xmax + 0.008, ax.get_ylim()[1] * 0.5, f"+{(lb.score > xmax).sum()} teams\nabove {xmax}\n(not shown)",
            ha="right", fontsize=9, color=t["muted"])
    save(fig, "leaderboard", mode)


def fig_public_private(t, mode):
    d = pd.read_csv(RES / "submissions.csv")
    d = d.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(d))
    for i, r in d.iterrows():
        ax.plot([r.public, r.private], [i, i], color=t["neutral"], linewidth=2, zorder=1)
    ax.scatter(d.public, y, s=70, color=t["c1"], edgecolor=t["surface"], linewidth=2, zorder=3, label="Public (33% of test)")
    ax.scatter(d.private, y, s=70, color=t["c2"], edgecolor=t["surface"], linewidth=2, zorder=3, label="Private (67% of test)")
    best = d.private.idxmin()
    ax.text(d.private[best] + 0.006, best, f"best private {d.private[best]:.3f}", va="center", fontsize=9.5, color=t["ink"])
    ax.set_yticks(y, [f"{r.day} · {r.key}" for _, r in d.iterrows()])
    ax.grid(axis="y", visible=False)
    ax.axhline(4.5, color=t["grid"], linewidth=1)
    ax.set_xlabel("Score (normalised MAE, lower is better)")
    ax.set_title("Public vs private score for every submission")
    ax.legend(loc="lower right")
    save(fig, "public_vs_private", mode)


def fig_agreement(t, mode):
    s1 = pd.read_csv(RES / "submissions" / "S1_supported_depth.csv")
    a = pd.read_csv(RES / "submissions" / "A_plus_v2.csv")
    m = s1.merge(a, on="image_id", suffixes=("_s1", "_a"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    for ax, k in zip(axes, TAU):
        x, yv = m[k + "_s1"], m[k + "_a"]
        lo, hi = min(x.min(), yv.min()), max(x.max(), yv.max())
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=t["muted"], linewidth=1)
        ax.scatter(x, yv, s=18, color=t["c1"], alpha=0.65, edgecolor="none")
        mad = np.mean(np.abs(x - yv))
        ax.set_title(NAMES[k], fontsize=11.5)
        ax.text(0.03, 0.97, f"mean |Δ| = {mad:.2f}\n= {mad / TAU[k]:.2f} τ", transform=ax.transAxes,
                va="top", fontsize=9.5, color=t["ink"])
        ax.set_xlabel("Day 1 (S1)")
    axes[0].set_ylabel("Final (A+)")
    fig.suptitle("How much the final pipeline moved each of the 309 test predictions", x=0.01, ha="left",
                 fontweight="bold", fontsize=13, color=t["ink"])
    fig.tight_layout()
    save(fig, "pipeline_agreement", mode)


def fig_by_scanner(t, mode):
    a = pd.read_csv(RES / "submissions" / "A_plus_v2.csv")
    lay = pd.read_csv(RES / "test_layout.csv")[["image_id", "family"]]
    m = a.merge(lay, on="image_id")
    m["scanner"] = m.family.map(FAMILY_LABEL)
    order = m.scanner.value_counts().index.tolist()
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for ax, k in zip(axes, TAU):
        for i, sc in enumerate(order):
            v = m.loc[m.scanner == sc, k].to_numpy()
            ax.scatter(v, i + rng.uniform(-0.22, 0.22, len(v)), s=12, color=t["c1"], alpha=0.5, edgecolor="none")
            med = np.median(v)
            ax.plot([med, med], [i - 0.32, i + 0.32], color=t["ink"], linewidth=2)
        ax.set_title(NAMES[k], fontsize=11.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [f"{sc}  (n={(m.scanner == sc).sum()})" for sc in order])
    axes[0].invert_yaxis()
    fig.suptitle("Final predictions by scanner (dots = images, bar = median)", x=0.01, ha="left",
                 fontweight="bold", fontsize=13, color=t["ink"])
    fig.tight_layout()
    save(fig, "predictions_by_scanner", mode)


if __name__ == "__main__":
    for mode, t in THEMES.items():
        style(t)
        fig_leaderboard(t, mode)
        fig_public_private(t, mode)
        fig_agreement(t, mode)
        fig_by_scanner(t, mode)
    print("wrote", sorted(p.name for p in OUT.glob("*_*.png")))
