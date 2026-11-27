"""Improvement variants (per-window z-score, marker input, richer LightGBM features), selected on validation.

    python -m celia.improve --variant gru_z --seed 0 [--gap 0] [--smoke]

A run trains on the train split, selects on validation and writes the VALIDATION metrics plus the raw scores of the
validation and test windows to results/<E5_improve | E5_improve_gap<g>>/variants/<variant>/seed<N>/
(val.json, scores.npz). No test metric is computed here; scripts/e5_select.py computes test metrics only for the
variants chosen on validation.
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
from .metrics import pr_auc, roc_auc
from .models import (GRUClassifier, channel_stats, count_params, finetune, normalise, predict_logits,
                     pretrain)
from .splits import load_split
from .train import load_config
from .utils import get_device, set_seed
from .windows import make_windows

MARKERS = ("lyso", "tmrm", "ros")

# kind: gru (scratch) | ssl (next-frame pretraining) | lgb ; norm: none | z (per-window z-score) ; marker: input
VARIANTS = {
    "lgb_base": dict(kind="lgb", norm="none", marker=False, feats="v1"),
    "lgb_base_marker": dict(kind="lgb", norm="none", marker=True, feats="v1"),
    "lgb_rich": dict(kind="lgb", norm="none", marker=False, feats="v2"),
    "lgb_rich_marker": dict(kind="lgb", norm="none", marker=True, feats="v2"),
    "lgb_rich_z": dict(kind="lgb", norm="z", marker=False, feats="v2"),
    "lgb_rich_z_marker": dict(kind="lgb", norm="z", marker=True, feats="v2"),
    "gru_base": dict(kind="gru", norm="none", marker=False),
    "gru_z": dict(kind="gru", norm="z", marker=False),
    "gru_marker": dict(kind="gru", norm="none", marker=True),
    "gru_z_marker": dict(kind="gru", norm="z", marker=True),
    "ssl_base": dict(kind="ssl", norm="none", marker=False),
    "ssl_z": dict(kind="ssl", norm="z", marker=False),
    "ssl_marker": dict(kind="ssl", norm="none", marker=True),
    "ssl_z_marker": dict(kind="ssl", norm="z", marker=True),
}


def experiment_dir(gap: int, results_dir: str = "results", hist: int = 20) -> Path:
    name = "E5_improve" if gap == 0 and hist == 20 else (f"E5_improve_gap{gap}" if hist == 20 else f"E5_improve_hist{hist}")
    return Path(results_dir) / name / "variants"


def _onehot(markers: np.ndarray) -> np.ndarray:
    return (markers[:, None] == np.array(MARKERS)[None, :]).astype(np.float32)


def val_report(y: np.ndarray, score: np.ndarray, markers: np.ndarray) -> dict:
    per = {m: dict(roc_auc=roc_auc(y[markers == m], score[markers == m]),
                   pr_auc=pr_auc(y[markers == m], score[markers == m]), n_pos=int(y[markers == m].sum()))
           for m in MARKERS}
    return dict(per_marker=per, macro_pr_auc=float(np.nanmean([per[m]["pr_auc"] if per[m]["pr_auc"] is not None else np.nan for m in MARKERS])),
                macro_roc_auc=float(np.nanmean([per[m]["roc_auc"] if per[m]["roc_auc"] is not None else np.nan for m in MARKERS])),
                overall=dict(roc_auc=roc_auc(y, score), pr_auc=pr_auc(y, score)))


def run_variant(variant: str, seed: int, gap: int = 0, hist: int = 20, smoke: bool = False,
                results_dir: str = "results", log=print, ckpt_dir: str | None = None) -> dict:
    """ckpt_dir: also save the trained model with its input normalisation, for scoring other data later."""
    spec = VARIANTS[variant]
    t0 = time.time()
    cfg = load_config("configs/e2_gap0.yaml")
    tc = cfg["train"]
    if os.environ.get("CELIA_THREADS"):
        tc["num_threads"] = int(os.environ["CELIA_THREADS"])
    set_seed(seed)
    device = get_device()
    if device.type == "cpu" and tc.get("num_threads"):
        torch.set_num_threads(tc["num_threads"])
    split = load_split(cfg["split"]["file"])
    if smoke:
        from .train import _smoke_units
        split = _smoke_units(split, "clean")
    w = make_windows(hist, 3, gap, True, "clean", unit_ids=[u for v in split.values() for u in v] if smoke else None)
    units = w.column("unit_id")
    idx = {k: np.flatnonzero(np.isin(units, v)) for k, v in split.items()}
    x = {k: w.x[i] for k, i in idx.items()}
    y = {k: w.y[i] for k, i in idx.items()}
    mk = {k: w.column("marker")[i] for k, i in idx.items()}
    del w
    log(f"[E5 {variant} | gap {gap} | seed {seed}] windows train/val/test = "
        f"{len(y['train']):,}/{len(y['val']):,}/{len(y['test']):,}")
    out = dict(variant=variant, spec=spec, seed=seed, gap=gap, hist=hist, smoke=smoke)
    floor = 0.1 * float(np.median(x["train"][:, :, 0].std(1)))     # train-only
    if spec["norm"] == "z":
        out["z_floor"] = floor

    if spec["kind"] == "lgb":
        zf = floor if spec["norm"] == "z" else None
        if spec["feats"] == "v1":
            feats = {k: baselines.engineered_features(x[k]) for k in x}
        else:
            feats = {k: baselines.features_v2(x[k], zf) for k in x}
        if spec["marker"]:
            code = {k: np.array([MARKERS.index(m) for m in mk[k]], dtype=np.float32)[:, None] for k in x}
            feats = {k: np.concatenate([feats[k], code[k]], axis=1) for k in x}
        fit = baselines.fit_lightgbm_feats(feats["train"], y["train"], feats["val"], y["val"], seed, tc["neg_frac"],
                                           cat_last=spec["marker"], num_threads=tc["num_threads"], log=log)
        b = fit["booster"]
        score = {k: b.predict(feats[k], raw_score=True, num_iteration=b.best_iteration) for k in ("val", "test")}
        out.update(n_params=None, epochs=fit["best_iteration"], best_epoch=fit["best_iteration"])
        if ckpt_dir:
            c = Path(ckpt_dir)
            c.mkdir(parents=True, exist_ok=True)
            b.save_model(str(c / f"{variant}_seed{seed}.txt"), num_iteration=b.best_iteration)
            (c / f"{variant}_seed{seed}.json").write_text(json.dumps(dict(z_floor=zf, marker=spec["marker"])))
    else:
        xs = {k: baselines.window_z(x[k], floor) if spec["norm"] == "z" else x[k] for k in x}
        mean, std = channel_stats(xs["train"])
        xn = {k: normalise(v, mean, std) for k, v in xs.items()}
        if spec["marker"]:
            xn = {k: np.concatenate([v, np.repeat(_onehot(mk[k])[:, None, :], v.shape[1], axis=1)], axis=-1)
                  for k, v in xn.items()}
        net = GRUClassifier(2, tc["hidden"], n_extra=3 if spec["marker"] else 0).to(device)
        out["n_params"] = count_params(net)
        max_epochs = 1 if smoke else tc["max_epochs"]
        if spec["kind"] == "ssl":
            ep = 1 if smoke else tc["pretrain_epochs"]
            out["pretrain_mse"] = pretrain(net, xn["train"], device, ep, seed, tc["lr"], 1024,
                                           None if smoke else tc["pretrain_max_windows"], log)
        res = finetune(net, xn["train"], y["train"], xn["val"], y["val"], device, seed, max_epochs,
                       tc["patience"], tc["neg_frac"], tc["lr"], tc["batch_size"], log)
        out.update(epochs=res["epochs_run"], best_epoch=res["best_epoch"], history=res["history"])
        score = {k: predict_logits(net, xn[k], device) for k in ("val", "test")}
        if ckpt_dir:
            c = Path(ckpt_dir)
            c.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state=net.state_dict(), mean=torch.from_numpy(np.asarray(mean)),
                            std=torch.from_numpy(np.asarray(std)), hidden=tc["hidden"], z_floor=floor,
                            norm=spec["norm"], marker=spec["marker"]), c / f"{variant}_seed{seed}.pt")

    out["val"] = val_report(y["val"], score["val"], mk["val"])
    out["runtime_sec"] = round(time.time() - t0, 1)
    log(f"  val macro PR-AUC {out['val']['macro_pr_auc']:.4f}  macro ROC-AUC {out['val']['macro_roc_auc']:.4f}  "
        f"[{out['runtime_sec']}s]")
    base_dir = Path(results_dir) / "_smoke" / "E5" if smoke else experiment_dir(gap, results_dir, hist)
    d = base_dir / variant / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "scores.npz", score_val=score["val"].astype(np.float32),
                        score_test=score["test"].astype(np.float32), y_val=y["val"].astype(np.int8),
                        y_test=y["test"].astype(np.int8), m_val=mk["val"].astype("U4"), m_test=mk["test"].astype("U4"),
                        base_rate=float(y["train"].mean()))
    (d / "val.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gap", type=int, default=0)
    ap.add_argument("--hist", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run_variant(a.variant, a.seed, a.gap, a.hist, a.smoke)


if __name__ == "__main__":
    main()
