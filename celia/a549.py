"""Second cell line (A549): loading, windows built on demand, and its own unit-level split.

Same file layout, same STATE columns and same event-time convention as Huh7 (0-based event frame = hours * 6 - 1),
but recordings have different lengths (132..181 frames), and there are far more windows than fit comfortably in
memory, so windows are materialised batch by batch from the trace array.

    python -m celia.a549 check     # counts per marker, format checks
    python -m celia.a549 split     # write splits/a549_split_v1.json once
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .data import EVENT, MARKERS, POS_INF, event_status, hours_to_frame, index_files, load_file
from .splits import MIN_EVENTS, N_CANDIDATE_SEEDS, VAL_FRAC, _pick, _score

DATA_DIR = "data/Data_A549"
CACHE = "data/cache/traj_a549_all.pkl"
SPLIT_FILE = "splits/a549_split_v1.json"
TEST_FRAC = 0.2           # Huh7 holds out 54 of 270 units


def load_all(data_dir: str = DATA_DIR, cache: str = CACHE):
    """All trajectories of the markers shared with Huh7: (x [N, max_frames] zero padded, meta). Cached."""
    if Path(cache).exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    files = index_files(data_dir)
    files = files[files.marker.isin(MARKERS)]
    traces_list, metas = [], []
    for f in files.itertuples():
        traces, hours = load_file(f.path, data_dir, fixed_length=False)
        n = len(traces)
        m = pd.DataFrame(dict(
            unit_id=f.unit_id, cell_id=[f"{f.unit_id}_{f.marker}_{i}" for i in range(1, n + 1)], date=f.date,
            condition=f.condition, marker=f.marker, n1=f.n1, n2=f.n2, cell_index=np.arange(1, n + 1),
            event_hours=hours, event_status=event_status(hours), n_frames=traces.shape[1]))
        m["event_frame"] = np.where(m.event_status == EVENT, hours_to_frame(hours), np.nan)
        traces_list.append(traces.astype(np.float32))
        metas.append(m)
    meta = pd.concat(metas, ignore_index=True)
    x = np.zeros((len(meta), int(meta.n_frames.max())), dtype=np.float32)
    i = 0
    for t in traces_list:
        x[i:i + len(t), :t.shape[1]] = t
        i += len(t)
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump((x, meta), fh, protocol=4)
    return x, meta


def clean_trajectories():
    """Clean label policy: finite event time -> event, +Inf -> no event, -Inf and NaN dropped."""
    x, meta = load_all()
    keep = meta.event_status.isin([EVENT, POS_INF]).to_numpy()
    return x[keep], meta[keep].reset_index(drop=True)


def window_index(event_frame: np.ndarray, n_frames: np.ndarray, hist: int = 20, horizon: int = 3, gap: int = 0,
                 censor: bool = True):
    """(traj_idx, t_end, y) for every valid window; same rules as celia.windows, with a per-trace length."""
    t_end = np.arange(hist - 1, int(n_frames.max()) - gap - horizon)
    e, t = event_frame[:, None], t_end[None, :]
    with np.errstate(invalid="ignore"):
        y = (t + gap < e) & (e <= t + gap + horizon)
        keep = t <= (n_frames[:, None] - 1 - gap - horizon)
        if censor:
            keep &= ~(e <= t)
        if gap > 0:
            keep &= ~((t < e) & (e <= t + gap))
    ti, tt = np.nonzero(keep)
    return ti.astype(np.int32), t_end[tt].astype(np.int16), y[keep].astype(np.uint8)


class LazyWindows:
    """Windows [level, dx] cut on demand; supports len(), slicing and integer-array indexing like an
    [M, hist, 2] array, so the training and prediction loops can use it unchanged."""

    def __init__(self, x, dx, traj_idx, t_end, hist: int = 20, mean=None, std=None):
        self.x, self.dx, self.traj_idx, self.t_end, self.hist = x, dx, traj_idx, t_end, hist
        self.mean, self.std = mean, std
        self._off = np.arange(-hist + 1, 1)

    def __len__(self) -> int:
        return len(self.traj_idx)

    def __getitem__(self, key) -> np.ndarray:
        rows = self.traj_idx[key][:, None]
        cols = self.t_end[key].astype(np.int64)[:, None] + self._off
        out = np.stack([self.x[rows, cols], self.dx[rows, cols]], axis=-1)
        if self.mean is not None:
            out = ((out - self.mean) / self.std).astype(np.float32)
        return out

    def select(self, mask) -> "LazyWindows":
        return LazyWindows(self.x, self.dx, self.traj_idx[mask], self.t_end[mask], self.hist, self.mean, self.std)

    def normalised(self, mean, std) -> "LazyWindows":
        return LazyWindows(self.x, self.dx, self.traj_idx, self.t_end, self.hist, np.float32(mean), np.float32(std))

    def channel_stats(self, chunk: int = 200_000):
        n, s, ss = 0, np.zeros(2), np.zeros(2)
        for i in range(0, len(self), chunk):
            v = self[slice(i, i + chunk)].reshape(-1, 2).astype(np.float64)
            n += len(v)
            s += v.sum(0)
            ss += (v ** 2).sum(0)
        mean = s / n
        std = np.sqrt(np.maximum(ss / n - mean ** 2, 0))
        return mean.astype(np.float32), np.where(std > 0, std, 1.0).astype(np.float32)


def make_windows_a549(gap: int = 0, censor: bool = True):
    """All clean-policy windows: (LazyWindows, y, per-window marker, per-window unit_id, meta)."""
    x, meta = clean_trajectories()
    dx = np.zeros_like(x)
    dx[:, 1:] = np.diff(x, axis=1)
    ti, te, y = window_index(meta.event_frame.to_numpy(), meta.n_frames.to_numpy(), gap=gap, censor=censor)
    marker = meta.marker.to_numpy().astype("U4")[ti]
    unit = meta.unit_id.to_numpy().astype("U40")[ti]
    return LazyWindows(x, dx, ti, te), y, marker, unit, meta


def create_split(path: str = SPLIT_FILE) -> dict:
    """Same procedure as the Huh7 split: stratified by condition x date, seed chosen from a fixed range by how
    evenly fitted events spread over markers and conditions. No model output is involved."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; the split is fixed and must not be regenerated")
    _, meta = load_all()
    ev = meta.assign(is_event=meta.event_status == EVENT)
    u = ev.groupby("unit_id").agg(condition=("condition", "first"), date=("date", "first"),
                                  cells=("cell_id", "size")).reset_index()
    for m in MARKERS:
        u[f"ev_{m}"] = u.unit_id.map(ev[ev.marker == m].groupby("unit_id").is_event.sum()).fillna(0).astype(int)
    for c in ["CTRL", "NP25", "NP100", "STS"]:
        u[f"evc_{c}"] = np.where(u.condition == c, u[["ev_lyso", "ev_tmrm", "ev_ros"]].sum(axis=1), 0)
    n_test = int(round(TEST_FRAC * len(u)))
    best = None
    for seed in range(N_CANDIDATE_SEEDS):
        rng = np.random.default_rng(seed)
        test = _pick(u, n_test, rng)
        dev = u[~u.unit_id.isin(test)]
        val = _pick(dev, int(round(VAL_FRAC * len(dev))), rng)
        train = dev[~dev.unit_id.isin(val)].unit_id.tolist()
        s = dict(train=sorted(train), val=sorted(val), test=sorted(test))
        sc = _score(u, s)
        if sc is not None and (best is None or sc < best[0]):
            best = (sc, seed, s)
    if best is None:
        raise RuntimeError("no candidate seed gave every split enough events for every marker")
    score, seed, s = best
    out = dict(version=1, cell_line="A549", strata="condition x date", n_units=len(u), selected_seed=seed,
               selection=dict(candidates=N_CANDIDATE_SEEDS, criterion="max |event share - unit share| over "
                              "markers and conditions in train/val/test", score=round(score, 4),
                              min_events_per_marker=MIN_EVENTS),
               sizes={k: len(v) for k, v in s.items()}, units=s)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def check() -> dict:
    """Counts and format checks, written to results/E6_a549_transfer/data_check.json."""
    from .data import load_trajectories

    x, meta = load_all()
    huh = load_trajectories("data/Data_Huh7", "old").meta
    out = dict(markers_all_a549=sorted(index_files(DATA_DIR).marker.unique().tolist()),
               markers_used=list(MARKERS),
               frames_per_recording={int(k): int(v) for k, v in
                                     meta.drop_duplicates(["unit_id", "marker"]).n_frames.value_counts().items()},
               units=int(meta.unit_id.nunique()), files=int(meta.groupby(["unit_id", "marker"]).ngroups))
    for name, m in [("A549", meta), ("Huh7", huh)]:
        rows = {}
        for mk, g in m.groupby("marker"):
            s = g.event_status
            ev = g[s == EVENT]
            rows[mk] = dict(trajectories_all=len(g), events=int(len(ev)), no_event_posinf=int((s == POS_INF).sum()),
                            excluded_neginf=int((s == "neg_inf").sum()), excluded_nan=int((s == "nan").sum()),
                            clean_trajectories=int(s.isin([EVENT, POS_INF]).sum()),
                            event_hours_median=float(ev.event_hours.median()),
                            event_hours_min=float(ev.event_hours.min()), event_hours_max=float(ev.event_hours.max()))
        out[f"counts_{name}"] = rows
    hx = load_trajectories("data/Data_Huh7", "old")
    out["median_level"] = {
        "A549": {mk: float(np.median(np.concatenate([x[i, :n] for i, n in
                 zip(np.flatnonzero(meta.marker == mk), meta.n_frames[meta.marker == mk])]))) for mk in MARKERS},
        "Huh7": {mk: float(np.median(hx.x[(hx.meta.marker == mk).to_numpy()])) for mk in MARKERS}}
    w, y, marker, unit, _ = make_windows_a549()
    out["windows_clean_gap0"] = dict(total=int(len(y)), positives=int(y.sum()),
                                     per_marker={mk: dict(windows=int((marker == mk).sum()),
                                                          positives=int(y[marker == mk].sum())) for mk in MARKERS})
    if Path(SPLIT_FILE).exists():
        sp = json.loads(Path(SPLIT_FILE).read_text())["units"]
        out["split"] = {k: dict(units=len(v), windows=int(np.isin(unit, v).sum()),
                                positives=int(y[np.isin(unit, v)].sum())) for k, v in sp.items()}
    d = Path("results/E6_a549_transfer")
    d.mkdir(parents=True, exist_ok=True)
    (d / "data_check.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "split"])
    a = ap.parse_args()
    if a.cmd == "split":
        out = create_split()
        print({k: v for k, v in out.items() if k != "units"})
    else:
        print(json.dumps(check(), indent=1))


if __name__ == "__main__":
    main()
