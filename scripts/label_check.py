"""Visual check of the labels: positive windows, event frame and censored (dropped) windows.

Uses the main dataset (label_policy=clean, censor=True, gap=0). Output: figures/label_check.png
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from celia.windows import make_windows, get_trajectories  # noqa: E402

HIST, HORIZON, GAP = 20, 3, 0
w = make_windows(HIST, HORIZON, GAP, True, "clean")
tr = get_trajectories("clean")
ev = tr.meta.event_frame.to_numpy()
rng = np.random.default_rng(0)
cand = np.flatnonzero(np.isfinite(ev) & (ev > HIST + 10) & (ev < 160))
five = rng.choice(cand, 5, replace=False)
early = np.flatnonzero(np.isfinite(ev) & (ev > HIST + 10) & (ev < 50))
picks = list(five) + [int(rng.choice(early))]

t_all = np.arange(HIST - 1, 180 - GAP - HORIZON)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 13.5, "legend.fontsize": 11.5})
fig, axes = plt.subplots(3, 2, figsize=(15, 11.5), layout="constrained")
for ax, ti, i in zip(axes.ravel(), picks, range(6)):
    m = tr.meta.iloc[ti]
    e = ev[ti]
    sel = w.traj_idx == ti
    te, ye = w.t_end[sel], w.y[sel]
    pos_t = te[ye == 1]
    dropped = np.setdiff1d(t_all, te)
    ax.plot(np.arange(180), tr.x[ti], color="0.25", lw=1)
    ax.axvline(e, color="#b2182b", ls="--", lw=1.2, label=f"event frame {e:.2f}")
    for t in dropped:
        ax.axvspan(t - 0.5, t + 0.5, color="0.85", lw=0, zorder=0)
    for t in pos_t:
        ax.axvspan(t - 0.5, t + 0.5, color="#fdae61", lw=0, alpha=0.9, zorder=1)
    ax.plot([], [], color="#fdae61", lw=6, label=f"positive window ends (n={len(pos_t)})")
    ax.plot([], [], color="0.85", lw=6, label=f"dropped, event <= t (n={len(dropped)})")
    kind = "post-event windows dropped" if i == 5 else "positive windows"
    ax.set_title(f"{m.marker} | {m.date} {m.condition} {m.unit_id.split('_', 2)[2]} cell {m.cell_index}  ({kind})",
                 fontsize=13.5)
    ax.set_xlabel("frame (0-based); shading = window end t")
    ax.legend(fontsize=11.5, loc="best")
fig.suptitle(f"Label check: hist={HIST}, horizon={HORIZON}, gap={GAP}, censor=True, label_policy=clean", fontsize=16)
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/label_check.png", dpi=300)
# numeric check: every positive window must satisfy t < e <= t + horizon, and no kept window has e <= t
ye_ok = True
for ti in picks:
    sel = w.traj_idx == ti
    te, ye = w.t_end[sel].astype(float), w.y[sel]
    e = ev[ti]
    ye_ok &= bool(np.all(ye == ((te < e) & (e <= te + HORIZON))) and np.all(te < e))
print("label rule verified on plotted cells:", ye_ok)
print("saved figures/label_check.png")
