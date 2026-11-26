"""Sliding windows over single-cell traces with future-event labels.

A window ends at frame t (0-based) and holds frames t-hist+1..t with two channels:
[level x_t, first difference dx_t = x_t - x_{t-1}] (dx is 0 at frame 0 of a trace).
With e the 0-based fitted event frame (NaN = no event):

    label = 1  if  t + gap < e <= t + gap + horizon
    censor:      drop windows with e <= t (event already happened)
    gap > 0:     drop windows with t < e <= t + gap (event inside the gap)

Window ends run from hist-1 to 179 - gap - horizon so the whole label span lies inside the recording.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import LABEL_POLICIES, N_FRAMES, load_trajectories

DATA_DIR = "data/Data_Huh7"
CACHE_DIR = "data/cache"


@dataclass
class Windows:
    x: np.ndarray            # [M, hist, 2] float32: level, dx
    y: np.ndarray            # [M] uint8
    traj_idx: np.ndarray     # [M] int32, row in `traj`
    t_end: np.ndarray        # [M] int16
    traj: pd.DataFrame       # trajectory metadata (unit_id, cell_id, condition, marker, date, event_frame, ...)

    def __len__(self) -> int:
        return len(self.y)

    def column(self, name: str) -> np.ndarray:
        """Per-window values of a trajectory-level column (e.g. 'unit_id', 'marker', 'condition')."""
        return self.traj[name].to_numpy()[self.traj_idx]

    def meta(self) -> pd.DataFrame:
        """Per-window metadata: unit_id, cell_id, condition, marker, date, t_end, event_frame."""
        cols = ["unit_id", "cell_id", "condition", "marker", "date", "event_frame"]
        m = self.traj[cols].iloc[self.traj_idx].reset_index(drop=True)
        m["t_end"] = self.t_end
        return m

    def subset(self, mask: np.ndarray) -> "Windows":
        return Windows(self.x[mask], self.y[mask], self.traj_idx[mask], self.t_end[mask], self.traj)


def get_trajectories(label_policy: str, data_dir: str = DATA_DIR, cache_dir: str = CACHE_DIR):
    """Trajectories (x [N,180], meta) for a label policy, cached because parsing 540 files is slow."""
    f = Path(cache_dir) / f"traj_{label_policy}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    tr = load_trajectories(data_dir, label_policy)
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "wb") as fh:
        pickle.dump(tr, fh, protocol=4)
    return tr


def _build(x: np.ndarray, event_frame: np.ndarray, hist: int, horizon: int, gap: int, censor: bool):
    n = x.shape[0]
    dx = np.zeros_like(x)
    dx[:, 1:] = np.diff(x, axis=1)
    t_end = np.arange(hist - 1, N_FRAMES - gap - horizon)            # [T]
    e = event_frame[:, None]                                          # [N,1], NaN = no event
    t = t_end[None, :]
    with np.errstate(invalid="ignore"):                               # NaN compares False
        y = (t + gap < e) & (e <= t + gap + horizon)
        keep = np.ones(y.shape, dtype=bool)
        if censor:
            keep &= ~(e <= t)
        if gap > 0:
            keep &= ~((t < e) & (e <= t + gap))
    win = np.lib.stride_tricks.sliding_window_view
    n_t = len(t_end)
    lv = win(x, hist, axis=1)[:, :n_t]                                # [N,T,hist]
    df = win(dx, hist, axis=1)[:, :n_t]
    xw = np.stack([lv[keep], df[keep]], axis=-1).astype(np.float32)   # [M,hist,2]
    ti, tt = np.nonzero(keep)
    return xw, y[keep].astype(np.uint8), ti.astype(np.int32), t_end[tt].astype(np.int16)


def make_windows(hist: int = 20, horizon: int = 3, gap: int = 0, censor: bool = True,
                 label_policy: str = "clean", unit_ids=None, data_dir: str = DATA_DIR,
                 cache_dir: str = CACHE_DIR) -> Windows:
    """Build (or load from the cache) all windows for one parameter set.

    The cache key covers every parameter. A `unit_ids` subset (used for smoke runs) is never cached.
    """
    if label_policy not in LABEL_POLICIES:
        raise ValueError(f"label_policy must be one of {LABEL_POLICIES}")
    tr = get_trajectories(label_policy, data_dir, cache_dir)
    key = f"win_h{hist}_hor{horizon}_gap{gap}_cens{int(censor)}_{label_policy}"
    d = Path(cache_dir) / key
    if unit_ids is None and (d / "y.npy").exists():
        return Windows(np.load(d / "x.npy"), np.load(d / "y.npy"), np.load(d / "traj_idx.npy"),
                       np.load(d / "t_end.npy"), tr.meta)
    meta, x = tr.meta, tr.x
    if unit_ids is not None:
        sel = np.flatnonzero(meta.unit_id.isin(set(unit_ids)).to_numpy())
        meta, x = meta.iloc[sel].reset_index(drop=True), x[sel]
    xw, y, ti, te = _build(x, meta.event_frame.to_numpy(), hist, horizon, gap, censor)
    if unit_ids is None:
        d.mkdir(parents=True, exist_ok=True)
        for name, a in [("x", xw), ("y", y), ("traj_idx", ti), ("t_end", te)]:
            np.save(d / f"{name}.npy", a)
    return Windows(xw, y, ti, te, meta)


if __name__ == "__main__":
    # sanity check against the lost pipeline's window count
    w = make_windows(20, 3, 0, False, "old")
    print(f"label_policy=old gap=0 censor=False: windows={len(w):,} positives={int(w.y.sum()):,} "
          f"rate={w.y.mean():.4%}")
