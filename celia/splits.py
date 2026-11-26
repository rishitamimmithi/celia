"""Unit-level train/val/test split, stratified by condition x date, written once to splits/split_v1.json.

An experimental unit is (date, condition, n1, n2); all windows of a unit stay in one split. The split is
created once and reused for every experiment: `create_split` refuses to overwrite an existing file.

The seed is chosen from a fixed candidate range by how evenly fitted events (finite event times, any marker)
spread over markers and conditions across val/test. No model output or test metric is involved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .windows import CACHE_DIR, DATA_DIR, Windows, get_trajectories, make_windows

SPLIT_FILE = "splits/split_v1.json"
N_TEST = 54
VAL_FRAC = 0.2
N_CANDIDATE_SEEDS = 500
MIN_EVENTS = 30          # per marker in every split


def _allocate(sizes: dict, k: int) -> dict:
    """Split k picks over strata proportionally to their size (largest remainder), at most size each."""
    total = sum(sizes.values())
    exact = {s: k * n / total for s, n in sizes.items()}
    take = {s: int(np.floor(v)) for s, v in exact.items()}
    left = k - sum(take.values())
    for s in sorted(sizes, key=lambda s: exact[s] - take[s], reverse=True)[:left]:
        take[s] += 1
    return {s: min(take[s], sizes[s]) for s in sizes}


def _pick(units: pd.DataFrame, k: int, rng: np.random.Generator) -> list:
    """Pick k unit_ids stratified by (condition, date)."""
    groups = {s: g.unit_id.tolist() for s, g in units.groupby(["condition", "date"])}
    take = _allocate({s: len(v) for s, v in groups.items()}, k)
    chosen = []
    for s in sorted(groups):
        ids = groups[s]
        chosen += [ids[i] for i in rng.permutation(len(ids))[: take[s]]]
    return chosen


def _unit_table(data_dir, cache_dir) -> pd.DataFrame:
    meta = get_trajectories("old", data_dir, cache_dir).meta
    ev = meta.assign(is_event=meta.event_status == "event")
    u = ev.groupby("unit_id").agg(condition=("condition", "first"), date=("date", "first"),
                                  cells=("cell_id", "size")).reset_index()
    for m in ["lyso", "tmrm", "ros"]:
        u[f"ev_{m}"] = u.unit_id.map(ev[ev.marker == m].groupby("unit_id").is_event.sum()).fillna(0).astype(int)
    for c in ["CTRL", "NP25", "NP100", "STS"]:
        u[f"evc_{c}"] = np.where(u.condition == c, u[["ev_lyso", "ev_tmrm", "ev_ros"]].sum(axis=1), 0)
    return u


def _split_once(u: pd.DataFrame, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    test = _pick(u, N_TEST, rng)
    dev = u[~u.unit_id.isin(test)]
    val = _pick(dev, int(round(VAL_FRAC * len(dev))), rng)
    train = dev[~dev.unit_id.isin(val)].unit_id.tolist()
    return dict(train=sorted(train), val=sorted(val), test=sorted(test))


def _score(u: pd.DataFrame, s: dict):
    """Worst deviation of event shares (per marker, per condition) from the unit share; None if a marker is too rare."""
    cols = [c for c in u.columns if c.startswith(("ev_", "evc_"))]
    tot = u[cols].sum()
    worst = 0.0
    for name, ids in s.items():
        sub = u[u.unit_id.isin(ids)][cols].sum()
        if (sub[[c for c in cols if c.startswith("ev_")]] < MIN_EVENTS).any():
            return None
        target = len(ids) / len(u)
        share = sub / tot
        worst = max(worst, float((share - target).abs().max()))
    return worst


def create_split(path: str = SPLIT_FILE, data_dir: str = DATA_DIR, cache_dir: str = CACHE_DIR) -> dict:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; the split is fixed and must not be regenerated")
    u = _unit_table(data_dir, cache_dir)
    best = None
    for seed in range(N_CANDIDATE_SEEDS):
        s = _split_once(u, seed)
        sc = _score(u, s)
        if sc is not None and (best is None or sc < best[0]):
            best = (sc, seed, s)
    if best is None:
        raise RuntimeError("no candidate seed gave every split enough events for every marker")
    score, seed, s = best
    out = dict(version=1, strata="condition x date", n_units=len(u), selected_seed=seed,
               selection=dict(candidates=N_CANDIDATE_SEEDS, criterion="max |event share - unit share| over "
                              "markers and conditions in train/val/test", score=round(score, 4),
                              min_events_per_marker=MIN_EVENTS),
               sizes={k: len(v) for k, v in s.items()}, units=s)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def load_split(path: str = SPLIT_FILE) -> dict:
    d = json.loads(Path(path).read_text())["units"]
    ids = [x for v in d.values() for x in v]
    assert len(ids) == len(set(ids)), "unit overlap between splits"
    return d


def split_table(w: Windows, split: dict) -> pd.DataFrame:
    """Units, cells (trajectories), windows and positives per split, overall and by marker / condition."""
    unit = w.column("unit_id")
    rows = []
    for name, ids in split.items():
        in_split = set(ids)
        tmask = w.traj.unit_id.isin(in_split).to_numpy()
        wmask = np.isin(unit, list(in_split))
        for by in [None, "marker", "condition"]:
            levels = [("all", None)] if by is None else [(v, v) for v in sorted(w.traj[by].unique())]
            for label, v in levels:
                tm = tmask if by is None else tmask & (w.traj[by].to_numpy() == v)
                wm = wmask if by is None else wmask & (w.column(by) == v)
                units = w.traj.unit_id[tm].nunique()
                rows.append(dict(split=name, group=label, units=units, cells=int(tm.sum()),
                                 windows=int(wm.sum()), positives=int(w.y[wm].sum()),
                                 pos_rate=float(w.y[wm].mean()) if wm.any() else np.nan))
    return pd.DataFrame(rows)


def print_table(w: Windows, split: dict) -> None:
    t = split_table(w, split)
    t["pos_rate"] = (t.pos_rate * 100).round(3).astype(str) + "%"
    print(t.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["create", "report"])
    ap.add_argument("--policy", default="clean")
    ap.add_argument("--censor", type=int, default=1)
    ap.add_argument("--gap", type=int, default=0)
    a = ap.parse_args()
    if a.action == "create":
        out = create_split()
        print({k: v for k, v in out.items() if k != "units"})
    split = load_split()
    sets = {k: set(v) for k, v in split.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    print("units:", {k: len(v) for k, v in split.items()}, "| total", sum(len(v) for v in split.values()),
          "| overlap: none")
    w = make_windows(20, 3, a.gap, bool(a.censor), a.policy)
    print(f"\nlabel_policy={a.policy} censor={bool(a.censor)} gap={a.gap}: {len(w):,} windows, {int(w.y.sum()):,} positives")
    print_table(w, split)


if __name__ == "__main__":
    main()
