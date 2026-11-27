"""Loading of the Huh7 single-cell traces and their fitted event times.

Layout on disk:
    <data_dir>/Raw/<date>/<cond>/<marker>/<n1>_<n2>_<date>.txt
    <data_dir>/Fitted/<date>/<cond>/<marker>/<stem>_ALL_{PARAMS,SIMULATED,STATE}_<HHMM>.csv

Raw files are 180 rows (frames) x (1 + n_cells) columns; column 0 is the 1-based frame index.
STATE column 1 is the event time in hours; the 1-based frame is hours * 6, so the 0-based
frame used everywhere in this package is hours * 6 - 1.

An experimental unit is (date, condition, n1, n2); it always holds exactly two files with
different markers.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_FRAMES = 180
FRAMES_PER_HOUR = 6
CONDITIONS = ("CTRL", "NP25", "NP100", "STS")
MARKERS = ("lyso", "tmrm", "ros")
LABEL_POLICIES = ("clean", "old")

# How a fitted event time is interpreted. -Inf: fit has no rising part (cell already past its peak or
# not a valid breakdown); +Inf: no breakdown within the recording; NaN: detection failed or ambiguous.
EVENT, NEG_INF, POS_INF, NAN = "event", "neg_inf", "pos_inf", "nan"

_COND = {c.lower(): c for c in CONDITIONS}
_RAW_NAME = re.compile(r"(\d+)_(\d+)_(\d{8})\.txt")


def normalise_condition(name: str) -> str:
    try:
        return _COND[name.lower()]
    except KeyError:
        raise ValueError(f"unknown condition folder: {name!r}") from None


def make_unit_id(date: str, cond: str, n1: int, n2: int) -> str:
    return f"{date}_{cond}_{n1}_{n2}"


def hours_to_frame(hours):
    """Event time in hours -> 0-based (fractional) frame position.

    The fitted time axis starts at 1/6 h for the first frame, so frame number (1-based) = hours * 6
    and the 0-based position is hours * 6 - 1. An earlier version of this pipeline compared hours * 6
    (1-based) against 0-based window ends; that put every event one frame late, so windows were
    labelled positive for events up to one frame in the past. It gave 11,178 positives for the
    unfiltered setting; the correct 0-based convention gives 11,047.
    """
    return np.asarray(hours, dtype=float) * FRAMES_PER_HOUR - 1


def event_status(hours) -> np.ndarray:
    """Classify fitted event times: finite -> event, -Inf, +Inf, NaN."""
    h = np.asarray(hours, dtype=float)
    out = np.full(h.shape, NAN, dtype=object)
    out[np.isfinite(h)] = EVENT
    out[np.isneginf(h)] = NEG_INF
    out[np.isposinf(h)] = POS_INF
    return out


def index_files(data_dir) -> pd.DataFrame:
    """One row per raw file with parsed date/condition/marker/n1/n2 and unit_id."""
    raw_dir = Path(data_dir) / "Raw"
    rows = []
    for p in sorted(raw_dir.rglob("*.txt")):
        date, cond, marker = p.relative_to(raw_dir).parts[:3]
        m = _RAW_NAME.fullmatch(p.name)
        if m is None or m.group(3) != date:
            raise ValueError(f"unexpected raw file name/location: {p}")
        cond = normalise_condition(cond)
        n1, n2 = int(m.group(1)), int(m.group(2))
        rows.append(dict(path=p, date=date, condition=cond, marker=marker.lower(), n1=n1, n2=n2,
                         unit_id=make_unit_id(date, cond, n1, n2)))
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"no raw files under {raw_dir}")
    return df


def find_fit_file(raw_path: Path, data_dir, kind: str) -> Path:
    """Fit files carry a run stamp (<HHMM>) that varies between files, so match by glob."""
    data_dir = Path(data_dir)
    rel = raw_path.relative_to(data_dir / "Raw").parent
    hits = list((data_dir / "Fitted" / rel).glob(f"{raw_path.stem}_ALL_{kind}_*.csv"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {kind} file for {raw_path}, found {len(hits)}")
    return hits[0]


def load_file(raw_path, data_dir, fixed_length: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return (traces [n_cells, n_frames], event_hours [n_cells]) for one raw file.

    fixed_length=True requires the 180 frames of the Huh7 recordings; the A549 recordings differ in
    length, so they are read with fixed_length=False (frames must still be indexed 1..n_frames)."""
    raw_path = Path(raw_path)
    raw = np.loadtxt(raw_path, delimiter=",", ndmin=2)
    n_frames = N_FRAMES if fixed_length else raw.shape[0]
    if raw.shape[0] != n_frames or not np.array_equal(raw[:, 0], np.arange(1, n_frames + 1)):
        raise ValueError(f"{raw_path}: expected {n_frames} frames indexed 1..{n_frames}")
    traces = raw[:, 1:].T
    state = np.loadtxt(find_fit_file(raw_path, data_dir, "STATE"), delimiter=",", ndmin=2)
    if state.shape[0] != traces.shape[0] or not np.array_equal(state[:, 0], np.arange(1, len(state) + 1)):
        raise ValueError(f"{raw_path}: STATE rows do not match the {traces.shape[0]} cells")
    return traces, state[:, 1]


@dataclass
class Trajectories:
    x: np.ndarray          # [N, 180] float32 fluorescence
    meta: pd.DataFrame     # one row per trajectory, same order as x

    def __len__(self) -> int:
        return len(self.x)


def load_trajectories(data_dir="data/Data_Huh7", label_policy: str = "clean") -> Trajectories:
    """Load all trajectories with event labels.

    meta columns: unit_id, cell_id, date, condition, marker, n1, n2, cell_index (1-based in file),
    event_hours, event_status, event_frame (0-based, float; NaN = no event).

    label_policy:
      "old":   every non-finite event time means "no event"; all trajectories are kept.
      "clean": finite = event, +Inf = no event (breakdown after the end of the recording);
               -Inf and NaN trajectories are dropped (no usable label).
    """
    if label_policy not in LABEL_POLICIES:
        raise ValueError(f"label_policy must be one of {LABEL_POLICIES}, got {label_policy!r}")
    data_dir = Path(data_dir)
    xs, metas = [], []
    for f in index_files(data_dir).itertuples():
        traces, hours = load_file(f.path, data_dir)
        n = len(traces)
        m = pd.DataFrame(dict(
            unit_id=f.unit_id,
            cell_id=[f"{f.unit_id}_{f.marker}_{i}" for i in range(1, n + 1)],
            date=f.date, condition=f.condition, marker=f.marker, n1=f.n1, n2=f.n2,
            cell_index=np.arange(1, n + 1), event_hours=hours, event_status=event_status(hours)))
        m["event_frame"] = np.where(m.event_status == EVENT, hours_to_frame(hours), np.nan)
        if label_policy == "clean":
            keep = m.event_status.isin([EVENT, POS_INF]).to_numpy()
            traces, m = traces[keep], m[keep]
        xs.append(traces.astype(np.float32))
        metas.append(m)
    return Trajectories(np.concatenate(xs), pd.concat(metas, ignore_index=True))


def count_table(data_dir="data/Data_Huh7", label_policy: str = "clean") -> pd.DataFrame:
    """Trajectory / event counts per marker (and total) under one policy."""
    full = load_trajectories(data_dir, "old").meta  # keeps everything, status column intact
    rows = {}
    for name, g in list(full.groupby("marker")) + [("all", full)]:
        s = g.event_status
        kept = len(g) if label_policy == "old" else int(s.isin([EVENT, POS_INF]).sum())
        rows[name] = dict(
            files=g.groupby(["unit_id", "marker"]).ngroups, trajectories=kept, events=int((s == EVENT).sum()),
            no_event=int((s == POS_INF).sum()) if label_policy == "clean" else int((s != EVENT).sum()),
            excluded=len(g) - kept)
    return pd.DataFrame(rows).T


def main() -> None:
    ap = argparse.ArgumentParser(description="Print trajectory and event counts per marker.")
    ap.add_argument("--data-dir", default="data/Data_Huh7")
    args = ap.parse_args()
    files = index_files(args.data_dir)
    print(f"raw files: {len(files)}, units: {files.unit_id.nunique()}")
    for policy in LABEL_POLICIES:
        print(f"\nlabel_policy={policy}")
        print(count_table(args.data_dir, policy).to_string())


if __name__ == "__main__":
    main()
