"""Multi-cell-line and new-architecture runs.

    python -m celia.e6 huh7     --model lgb|ssl|scratch --seed N   # recreate the Huh7 models and save them
    python -m celia.e6 transfer --model lgb|ssl|scratch --seed N   # saved Huh7 model on all A549 windows
    python -m celia.e6 a549     --model lgb|ssl|scratch --seed N   # same procedure trained and tested on A549
    python -m celia.e6 arch     --model ssm|ode --seed N           # other recurrent cores on Huh7

The three models are the ones chosen earlier: improved LightGBM (rich features + per-window z-score features +
marker), SSL-GRU and scratch GRU. Selection (early stopping, calibration) always uses a validation split.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import baselines
from .a549 import SPLIT_FILE as A549_SPLIT
from .a549 import make_windows_a549
from .improve import MARKERS, run_variant, val_report
from .metrics import Platt, evaluate
from .models import (GRUClassifier, channel_stats, count_params, finetune, normalise, predict_logits,
                     pretrain)
from .splits import load_split
from .train import load_config
from .utils import get_device, set_seed
from .windows import make_windows

VARIANT = {"lgb": "lgb_rich_z_marker", "ssl": "ssl_base", "scratch": "gru_base"}
MODEL_KEY = {"lgb": "improved_lgbm", "ssl": "ssl_gru", "scratch": "scratch_gru"}
ARCH_DIR = {"ssm": ("E6_ssm", "selective_ssm"), "ode": ("E6_ode", "ode_rnn")}
CKPT = Path("data/cache/models/huh7")
HUH7_RUNS = Path("data/cache/e6_huh7")
CHUNK = 100_000


def _train_cfg() -> dict:
    tc = load_config("configs/e2_gap0.yaml")["train"]
    if os.environ.get("CELIA_THREADS"):
        tc["num_threads"] = int(os.environ["CELIA_THREADS"])
    torch.set_num_threads(tc["num_threads"])
    return tc


def _codes(markers: np.ndarray) -> np.ndarray:
    """Marker index 0/1/2 (order of MARKERS), the categorical LightGBM column."""
    return np.select([markers == m for m in MARKERS], [0.0, 1.0, 2.0]).astype(np.float32)


class LazyFeatures:
    """LightGBM feature matrix computed for the requested rows only."""

    def __init__(self, windows, markers: np.ndarray, z_floor: float):
        self.w, self.m, self.floor = windows, markers, z_floor
        self.shape = (len(windows), baselines.features_v2(windows[slice(0, 1)], z_floor,
                                                          _codes(markers[:1])).shape[1])

    def __getitem__(self, key) -> np.ndarray:
        idx = np.arange(len(self.w))[key]
        return np.concatenate([baselines.features_v2(self.w[idx[i:i + CHUNK]], self.floor,
                                                     _codes(self.m[idx[i:i + CHUNK]]))
                               for i in range(0, len(idx), CHUNK)])


def _write(exp: str, model: str, seed: int, out: dict, results_dir: str = "results") -> None:
    d = Path(results_dir) / exp / model / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(out, indent=1, default=float))


def _base(exp, model, seed, **kw) -> dict:
    return dict(experiment=exp, model=model, seed=seed, gap=0, label_policy="clean", censor=True, hist=20,
                horizon=3, **kw)


def _test_block(y_val, s_val, y_test, s_test, m_test, base_rate) -> dict:
    platt = Platt(s_val, y_val)
    p_raw = 1 / (1 + np.exp(-s_test))
    return evaluate(y_test, s_test, p_raw, platt(s_test), base_rate, m_test)


# ---------------------------------------------------------------- Huh7 models and A549 transfer

def run_huh7(model: str, seed: int) -> None:
    run_variant(VARIANT[model], seed, results_dir=str(HUH7_RUNS), ckpt_dir=str(CKPT))


def load_huh7(model: str, seed: int):
    """Return score(windows, markers) -> raw scores for a saved Huh7 model (Huh7 train normalisation)."""
    v = VARIANT[model]
    if model == "lgb":
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(CKPT / f"{v}_seed{seed}.txt"))
        floor = json.loads((CKPT / f"{v}_seed{seed}.json").read_text())["z_floor"]
        threads = int(os.environ.get("CELIA_THREADS", 4))

        def score(w, m):
            f = LazyFeatures(w, m, floor)
            return np.concatenate([booster.predict(f[slice(i, i + CHUNK)], raw_score=True, num_threads=threads)
                                   for i in range(0, len(w), CHUNK)]).astype(np.float32)
        return score
    c = torch.load(CKPT / f"{v}_seed{seed}.pt", weights_only=True)
    net = GRUClassifier(2, c["hidden"])
    net.load_state_dict(c["state"])
    mean, std = c["mean"].numpy(), c["std"].numpy()
    return lambda w, m: predict_logits(net, w.normalised(mean, std), "cpu")


def run_transfer(model: str, seed: int) -> None:
    _train_cfg()
    v = VARIANT[model]
    huh = dict(np.load(HUH7_RUNS / "E5_improve" / "variants" / v / f"seed{seed}" / "scores.npz"))
    w, y, m, unit, _ = make_windows_a549()
    t0 = time.time()
    s = load_huh7(model, seed)(w, m)
    base = float(huh["base_rate"])
    out = _base("E6_a549_transfer", MODEL_KEY[model], seed, train_cell_line="Huh7", test_cell_line="A549",
                scope="all A549 windows, no retraining, Huh7 train normalisation, Platt from Huh7 validation")
    out["test"] = _test_block(huh["y_val"], huh["score_val"], y, s, m, base)
    sub = np.isin(unit, load_split(A549_SPLIT)["test"])
    out["test_a549_test_units"] = _test_block(huh["y_val"], huh["score_val"], y[sub], s[sub], m[sub], base)
    out["runtime_sec"] = round(time.time() - t0, 1)
    _write("E6_a549_transfer", MODEL_KEY[model], seed, out)
    print(model, seed, {k: round(b["roc_auc"], 4) for k, b in out["test"]["per_marker"].items()}, flush=True)


def run_a549(model: str, seed: int, smoke: bool = False) -> None:
    t0 = time.time()
    tc = _train_cfg()
    set_seed(seed)
    w, y_all, m, unit, _ = make_windows_a549()
    split = load_split(A549_SPLIT)
    if smoke:
        split = {k: v[:12] for k, v in split.items()}
    masks = {k: np.isin(unit, v) for k, v in split.items()}
    x = {k: w.select(i) for k, i in masks.items()}
    y = {k: y_all[i] for k, i in masks.items()}
    mk = {k: m[i] for k, i in masks.items()}
    print(f"[A549 {model} seed {seed}] windows {[len(v) for v in y.values()]}, positives "
          f"{[int(v.sum()) for v in y.values()]}", flush=True)
    # per-window spread of the level channel, train windows only (same definition as on Huh7)
    stds = np.concatenate([x["train"][slice(i, i + CHUNK)][:, :, 0].std(1) for i in range(0, len(y["train"]), CHUNK)])
    floor = 0.1 * float(np.median(stds))
    out = _base("E6_a549_ref", MODEL_KEY[model], seed, train_cell_line="A549", test_cell_line="A549",
                split_file=A549_SPLIT, smoke=smoke)
    if model == "lgb":
        f = {k: LazyFeatures(x[k], mk[k], floor) for k in x}
        f_val = f["val"][slice(None)]
        fit = baselines.fit_lightgbm_feats(f["train"], y["train"], f_val, y["val"], seed, tc["neg_frac"],
                                           cat_last=True, num_threads=tc["num_threads"])
        b = fit["booster"]
        score = {"val": b.predict(f_val, raw_score=True, num_iteration=b.best_iteration),
                 "test": np.concatenate([b.predict(f["test"][slice(i, i + CHUNK)], raw_score=True,
                                                   num_iteration=b.best_iteration)
                                         for i in range(0, len(y["test"]), CHUNK)])}
        out.update(best_epoch=fit["best_iteration"], n_params=None)
    else:
        mean, std = x["train"].channel_stats()
        xn = {k: v.normalised(mean, std) for k, v in x.items()}
        net = GRUClassifier(2, tc["hidden"])
        out["n_params"] = count_params(net)
        if model == "ssl":
            out["pretrain_mse"] = pretrain(net, xn["train"], "cpu", 1 if smoke else tc["pretrain_epochs"], seed,
                                           tc["lr"], 1024, None if smoke else tc["pretrain_max_windows"])
        res = finetune(net, xn["train"], y["train"], xn["val"], y["val"], "cpu", seed,
                       1 if smoke else tc["max_epochs"], tc["patience"], tc["neg_frac"], tc["lr"], tc["batch_size"])
        out.update(epochs=res["epochs_run"], best_epoch=res["best_epoch"], history=res["history"])
        score = {k: predict_logits(net, xn[k], "cpu") for k in ("val", "test")}
    out["val"] = val_report(y["val"], score["val"], mk["val"])
    out["test"] = _test_block(y["val"], score["val"], y["test"], score["test"], mk["test"], float(y["train"].mean()))
    out["runtime_sec"] = round(time.time() - t0, 1)
    _write("E6_a549_ref", MODEL_KEY[model], seed, out, "results/_smoke" if smoke else "results")
    print(f"  done: val macro PR-AUC {out['val']['macro_pr_auc']:.4f} [{out['runtime_sec']}s]", flush=True)


# ---------------------------------------------------------------- other recurrent cores on Huh7

def huh7_data(unit_ids: bool = False, smoke: bool = False):
    """Huh7 gap-0 windows normalised with train statistics, split by split_v1."""
    split = load_split("splits/split_v1.json")
    if smoke:
        from .train import _smoke_units
        split = _smoke_units(split, "clean")
    w = make_windows(20, 3, 0, True, "clean")
    unit = w.column("unit_id")
    idx = {k: np.flatnonzero(np.isin(unit, v)) for k, v in split.items()}
    x = {k: w.x[i] for k, i in idx.items()}
    y = {k: w.y[i] for k, i in idx.items()}
    mk = {k: w.column("marker")[i].astype("U4") for k, i in idx.items()}
    units = {k: unit[i].astype("U40") for k, i in idx.items()}
    del w
    mean, std = channel_stats(x["train"])
    for k in x:
        x[k] = normalise(x[k], mean, std)
    return (x, y, mk, units) if unit_ids else (x, y, mk)


def save_scores(d: Path, y, score, mk, base_rate) -> None:
    np.savez_compressed(d / "scores.npz", score_val=score["val"].astype(np.float32),
                        score_test=score["test"].astype(np.float32), y_val=y["val"].astype(np.int8),
                        y_test=y["test"].astype(np.int8), m_val=mk["val"], m_test=mk["test"], base_rate=base_rate)


def run_arch(model: str, seed: int, smoke: bool = False) -> None:
    from .arch import ARCHS

    t0 = time.time()
    tc = _train_cfg()
    set_seed(seed)
    x, y, mk = huh7_data(smoke=smoke)
    net = ARCHS[model]()
    exp, key = ARCH_DIR[model]
    out = _base(exp, key, seed, n_params=count_params(net), smoke=smoke)
    print(f"[{key} seed {seed}] parameters {out['n_params']}", flush=True)
    res = finetune(net, x["train"], y["train"], x["val"], y["val"], "cpu", seed, 1 if smoke else tc["max_epochs"],
                   tc["patience"], tc["neg_frac"], tc["lr"], tc["batch_size"])
    out.update(epochs=res["epochs_run"], best_epoch=res["best_epoch"], history=res["history"])
    score = {k: predict_logits(net, x[k], "cpu") for k in ("val", "test")}
    base = float(y["train"].mean())
    out["val"] = val_report(y["val"], score["val"], mk["val"])
    out["test"] = _test_block(y["val"], score["val"], y["test"], score["test"], mk["test"], base)
    out["runtime_sec"] = round(time.time() - t0, 1)
    _write(exp, key, seed, out, "results/_smoke" if smoke else "results")
    print(f"  done: val macro PR-AUC {out['val']['macro_pr_auc']:.4f} [{out['runtime_sec']}s]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["huh7", "transfer", "a549", "arch"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "huh7":
        run_huh7(a.model, a.seed)
    elif a.cmd == "transfer":
        run_transfer(a.model, a.seed)
    elif a.cmd == "a549":
        run_a549(a.model, a.seed, a.smoke)
    else:
        run_arch(a.model, a.seed, a.smoke)


if __name__ == "__main__":
    main()
