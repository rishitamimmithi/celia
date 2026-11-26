"""Figures that do not depend on model results: dataset_stats.png and pipeline_diagram.png.

    python scripts/static_figs.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import report  # noqa: E402,F401  (shared plot style)
from celia.splits import load_split  # noqa: E402
from celia.windows import get_trajectories, make_windows  # noqa: E402

INK, INK2, AXIS, GRID = report.INK, report.INK2, report.AXIS, report.GRID
MARKERS = ["lyso", "tmrm", "ros"]
NAMES = {"lyso": "Lyso", "tmrm": "TMRM", "ros": "ROS"}


def dataset_stats(path="figures/dataset_stats.png"):
    meta = get_trajectories("old").meta
    cats = [("event", "Event (finite time)", "#257de0", "white"),
            ("pos_inf", "No event in recording (+Inf)", "#84b9f3", INK),
            ("neg_inf", "Excluded: −Inf", "#6b6b6b", "white"),
            ("nan", "Excluded: NaN", "#c9c9c9", INK)]
    cnt = {m: {c[0]: int(((meta.marker == m) & (meta.event_status == c[0])).sum()) for c in cats} for m in MARKERS}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 7.5), layout="constrained", gridspec_kw=dict(width_ratios=[1.5, 1]))
    bottom = np.zeros(3)
    for key, label, col, txt in cats:
        v = np.array([cnt[m][key] for m in MARKERS])
        a1.bar(range(3), v, bottom=bottom, color=col, label=label, edgecolor="white", linewidth=2, width=0.62)
        for i, x in enumerate(v):
            if x > 150:
                a1.text(i, bottom[i] + x / 2, f"{x:,}", ha="center", va="center", fontsize=14, color=txt)
        bottom += v
    for i, t in enumerate(bottom):
        a1.text(i, t + 40, f"{int(t):,} cells", ha="center", va="bottom", fontsize=14, color=INK)
    a1.set_xticks(range(3), [NAMES[m] for m in MARKERS])
    a1.set_ylabel("Cells (trajectories)")
    a1.set_ylim(0, bottom.max() * 1.12)
    report._style(a1)
    a1.legend(loc="upper right", frameon=False, fontsize=13)
    kept = [cnt[m]["event"] + cnt[m]["pos_inf"] for m in MARKERS]
    share = [cnt[m]["event"] / k for m, k in zip(MARKERS, kept)]
    a2.bar(range(3), [100 * s for s in share], color="#257de0", width=0.55, edgecolor="white")
    for i, s in enumerate(share):
        a2.text(i, 100 * s + 1.5, f"{100 * s:.0f}%\n({cnt[MARKERS[i]]['event']:,} of {kept[i]:,})", ha="center",
                va="bottom", fontsize=14, color=INK)
    a2.set_xticks(range(3), [NAMES[m] for m in MARKERS])
    a2.set_ylim(0, 125)
    a2.set_yticks([0, 25, 50, 75, 100])
    a2.set_ylabel("Cells with an event (% of kept cells)")
    report._style(a2)
    tot = sum(sum(c.values()) for c in cnt.values())
    exc = sum(c["neg_inf"] + c["nan"] for c in cnt.values())
    fig.suptitle(f"Clean label policy: {tot - exc:,} of {tot:,} cells kept, {exc:,} excluded ({100 * exc / tot:.0f}%)",
                 fontsize=18, x=0.01, ha="left")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def pipeline(path="figures/pipeline_diagram.png"):
    meta = get_trajectories("old").meta
    sp = load_split()
    w = make_windows(20, 3, 0, True, "clean")
    n_cells = len(meta)
    n_clean = int(meta.event_status.isin(["event", "pos_inf"]).sum())
    steps = [
        ("Raw traces", [f"{meta.unit_id.nunique()} experimental units", f"{n_cells:,} single-cell traces",
                        "180 frames, 10 min each", "Huh7: Lyso, TMRM, ROS"]),
        ("Fit-based\nevent times", ["authors' curve fit", "frame = hours × 6 − 1",
                                   f"{n_clean:,} cells kept", "−Inf / NaN excluded"]),
        ("Windows", ["20 frames × [level, Δ]", "event in next 3 frames", "gap 0 / 30 / 60 min",
                     f"{len(w):,} windows"]),
        ("Unit-level\nsplit", [f"{len(sp['train'])} / {len(sp['val'])} / {len(sp['test'])} units (tr/val/test)",
                              "stratified: condition × date", "fixed once, no unit overlap",
                              "train-only normalisation"]),
        ("Models", ["SSL-GRU, scratch GRU", "LightGBM, slope rule", "marker prior (reference)",
                    "early stop on val PR-AUC"]),
        ("Per-marker\nevaluation", ["Lyso / TMRM / ROS + macro", "ROC-AUC, PR-AUC lift, BSS", "test split used once",
                                   "mean ± SD over seeds"]),
    ]
    W, H = 26.0, 6.6
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    bw, gap = 3.75, 0.55
    for i, (title, lines) in enumerate(steps):
        x0 = 0.25 + i * (bw + gap)
        ax.add_patch(FancyBboxPatch((x0, 0.6), bw, 5.4, boxstyle="round,pad=0.02,rounding_size=0.18",
                                    fc="#e7eefa", ec="#257de0", lw=2.2))
        ax.text(x0 + bw / 2, 5.45, f"{i + 1}", ha="center", va="center", fontsize=17, color="white",
                bbox=dict(boxstyle="circle,pad=0.25", fc="#257de0", ec="none"))
        ax.text(x0 + bw / 2, 4.5, title, ha="center", va="center", fontsize=18, fontweight="bold", color=INK,
                linespacing=1.15)
        for j, t in enumerate(lines):
            ax.text(x0 + bw / 2, 3.35 - j * 0.72, t, ha="center", va="center", fontsize=13, color=INK2)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x0 + bw + 0.05, 3.3), (x0 + bw + gap - 0.05, 3.3), arrowstyle="-|>",
                                         mutation_scale=28, lw=2.8, color=INK2))
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    dataset_stats()
    pipeline()
    print("saved figures/dataset_stats.png, figures/pipeline_diagram.png")
