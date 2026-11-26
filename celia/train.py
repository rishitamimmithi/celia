"""Train and evaluate one model on one configuration.

    python -m celia.train --config configs/e2_gap0.yaml --model ssl_gru --seed 0 [--smoke]

Metrics go to results/<experiment>/<model>/seed<N>/metrics.json (results/_smoke/... with --smoke).
Selection (checkpoint, k/sign of the slope rule, early stopping, Platt calibration) uses validation only;
the test split is evaluated once at the end.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import baselines
from .metrics import Platt, evaluate, pr_auc, roc_auc
from .models import (GRUClassifier, channel_stats, count_params, finetune, normalise, predict_logits,
                     pretrain)
from .splits import load_split
from .utils import get_device, set_seed
from .windows import get_trajectories, make_windows

MODELS = ("ssl_gru", "scratch_gru", "lightgbm", "slope", "marker_prior")
SMOKE_UNITS = dict(train=6, val=2, test=2)


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(Path("configs/base.yaml").read_text())
    for k, v in yaml.safe_load(Path(path).read_text()).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def _smoke_units(split: dict, label_policy: str) -> dict:
    meta = get_trajectories(label_policy).meta
    events = meta.groupby("unit_id").event_frame.apply(lambda s: int(s.notna().sum()))
    return {k: sorted(split[k], key=lambda u: -events.get(u, 0))[:n] for k, n in SMOKE_UNITS.items()}


def run(cfg: dict, model: str, seed: int, smoke: bool = False, results_dir: str = "results",
        log=print) -> dict:
    assert model in MODELS, model
    t_start = time.time()
    set_seed(seed)
    device = get_device()
    wc, tc = cfg["window"], cfg["train"]
    if device.type == "cpu" and tc.get("num_threads"):
        torch.set_num_threads(tc["num_threads"])
    split = load_split(cfg["split"]["file"])
    if smoke:
        split = _smoke_units(split, cfg["data"]["label_policy"])
    w = make_windows(wc["hist"], wc["horizon"], wc["gap"], wc["censor"], cfg["data"]["label_policy"],
                     unit_ids=[u for v in split.values() for u in v] if smoke else None)
    units = w.column("unit_id")
    idx = {k: np.flatnonzero(np.isin(units, v)) for k, v in split.items()}
    x = {k: w.x[i] for k, i in idx.items()}
    y = {k: w.y[i] for k, i in idx.items()}
    markers = {k: w.column("marker")[i] for k, i in idx.items()}
    log(f"[{cfg['experiment']} | {model} | seed {seed}{' | smoke' if smoke else ''}] device={device} "
        f"windows train/val/test = {len(y['train']):,}/{len(y['val']):,}/{len(y['test']):,}, positives "
        f"{int(y['train'].sum())}/{int(y['val'].sum())}/{int(y['test'].sum())}")

    out = dict(experiment=cfg["experiment"], model=model, seed=seed, smoke=smoke, device=str(device),
               label_policy=cfg["data"]["label_policy"], censor=wc["censor"], gap=wc["gap"], hist=wc["hist"],
               horizon=wc["horizon"], split_file=cfg["split"]["file"], train_config=tc)
    max_epochs = 1 if smoke else tc["max_epochs"]

    if model == "marker_prior":
        # score = train positive rate of the window's marker; no information from the trace itself
        base = float(y["train"].mean())
        rates = {m: float(y["train"][markers["train"] == m].mean()) for m in np.unique(markers["train"])}
        score = {k: np.array([rates.get(m, base) for m in markers[k]]) for k in ("val", "test")}
        out.update(n_params=len(rates), epochs=0, best_epoch=0, marker_rates=rates)
        p_raw = score["test"]
    elif model == "slope":
        rule = baselines.fit_slope_rule(x["val"], y["val"])
        score = {k: baselines.slope_scores(x[k], rule["k"], rule["sign"]) for k in ("val", "test")}
        out.update(n_params=0, epochs=0, best_epoch=0, slope_rule=rule)
        p_raw = None
    elif model == "lightgbm":
        fit = baselines.fit_lightgbm(x["train"], y["train"], x["val"], y["val"], seed, tc["neg_frac"], log)
        score = {k: baselines.lightgbm_scores(fit["booster"], x[k]) for k in ("val", "test")}
        out.update(n_params=None, n_trees=fit["best_iteration"], epochs=fit["best_iteration"],
                   best_epoch=fit["best_iteration"])
        p_raw = 1 / (1 + np.exp(-score["test"]))
    else:
        mean, std = channel_stats(x["train"])
        xn = {k: normalise(v, mean, std) for k, v in x.items()}
        net = GRUClassifier(2, tc["hidden"]).to(device)
        out["n_params"] = count_params(net)
        if model == "ssl_gru":
            ep = 1 if smoke else tc["pretrain_epochs"]
            out["pretrain_mse"] = pretrain(net, xn["train"], device, ep, seed, tc["lr"], 1024,
                                           None if smoke else tc["pretrain_max_windows"], log)
            out["pretrain_epochs"] = ep
        res = finetune(net, xn["train"], y["train"], xn["val"], y["val"], device, seed, max_epochs,
                       tc["patience"], tc["neg_frac"], tc["lr"], tc["batch_size"], log)
        out.update(epochs=res["epochs_run"], best_epoch=res["best_epoch"], history=res["history"])
        score = {k: predict_logits(net, xn[k], device) for k in ("val", "test")}
        p_raw = 1 / (1 + np.exp(-score["test"]))

    platt = Platt(score["val"], y["val"])
    base_rate = float(y["train"].mean())
    out["val"] = dict(roc_auc=roc_auc(y["val"], score["val"]), pr_auc=pr_auc(y["val"], score["val"]),
                      n_windows=len(y["val"]), n_pos=int(y["val"].sum()))
    out["test"] = evaluate(y["test"], score["test"], p_raw, platt(score["test"]), base_rate, markers["test"])
    out["runtime_sec"] = round(time.time() - t_start, 1)
    t = out["test"]["overall"]
    log(f"  test ROC-AUC {t['roc_auc']:.4f}  PR-AUC {t['pr_auc']:.4f}  lift {t['pr_auc_lift']:.2f}  "
        f"BSS(platt) {t['bss_platt']:.4f}  [{out['runtime_sec']}s]")

    d = Path(results_dir) / ("_smoke" if smoke else "") / cfg["experiment"] / model / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="10 units, 1 epoch")
    a = ap.parse_args()
    run(load_config(a.config), a.model, a.seed, a.smoke)


if __name__ == "__main__":
    main()
