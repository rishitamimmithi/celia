"""figures/a549_event_alignment.png: median trace around the fitted event time, Huh7 and A549, per marker.

If both cell lines use the same event-time convention, both curves should break down at the same position
relative to time 0.

    python scripts/a549_alignment.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import report  # noqa: E402
from celia.a549 import clean_trajectories  # noqa: E402
from celia.windows import get_trajectories  # noqa: E402

OFFSETS = np.arange(-18, 19)


def aligned(x, meta, n_frames, marker):
    rows = []
    for i in np.flatnonzero(((meta.marker == marker) & meta.event_frame.notna()).to_numpy()):
        n = int(n_frames[i])
        e = int(round(meta.event_frame.iat[i]))
        tr = x[i, :n]
        scale = np.percentile(tr, 95) - np.percentile(tr, 5)
        if not (0 <= e < n) or scale <= 0:
            continue
        r = np.full(len(OFFSETS), np.nan)
        ok = (e + OFFSETS >= 0) & (e + OFFSETS < n)
        r[ok] = (tr[e + OFFSETS[ok]] - tr[e]) / scale
        rows.append(r)
    return np.array(rows)


def main():
    huh = get_trajectories("clean")
    ax_x, ax_meta = clean_trajectories()
    sets = [("Huh7", huh.x, huh.meta, np.full(len(huh.x), 180), "#257de0"),
            ("A549", ax_x, ax_meta, ax_meta.n_frames.to_numpy(), "#f47230")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), layout="constrained", sharey=True)
    for ax, mk in zip(axes, report.MARKERS):
        for name, x, meta, n, colour in sets:
            r = aligned(x, meta, n, mk)
            ax.plot(OFFSETS * 10, np.nanmedian(r, 0), color=colour, lw=2.8, label=name)
            ax.fill_between(OFFSETS * 10, np.nanpercentile(r, 25, 0), np.nanpercentile(r, 75, 0), color=colour,
                            alpha=0.15, lw=0)
        ax.axvline(0, color=report.INK, ls="--", lw=1.4)
        ax.set_title(report.MARKER_NAME[mk], loc="left")
        ax.set_xlabel("Time relative to fitted event (min)")
        report._style(ax)
    axes[0].set_ylabel("Level − level at event\n(per cell, / 5–95% range)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, frameon=False)
    fig.supxlabel("Lines: median over cells with an event; bands: interquartile range.", fontsize=12.5)
    fig.savefig("figures/a549_event_alignment.png", dpi=200)
    print("saved figures/a549_event_alignment.png")


if __name__ == "__main__":
    main()
