"""GRU pretraining with biologically motivated objectives, followed by the usual fine-tuning.

    python -m celia.biossl run --variant bio_full --seed 0     # train, write VALIDATION metrics and scores
    python -m celia.biossl final                              # pick the variant on validation, test it once

Pretraining uses train windows only and never the event labels:
  multi : from the state at frame t predict the next 3 frames (level and difference)
  sign  : from the same state predict the sign of the least-squares level slope over frames t..t+3 (30 min),
          a proxy for "breaking down or not" computed from the trace itself; weight 0.5
  aug   : each window's raw intensity is scaled by U[0.8, 1.2] and shifted by U[-0.1, 0.1] train level SDs, which
          keeps the shape of the dynamics

Variants: bio_multi (multi), bio_multi_sign (multi + sign), bio_full (multi + sign + aug).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .e6 import _base, _test_block, _train_cfg, _write, huh7_data, save_scores
from .improve import MARKERS, val_report
from .models import GRUClassifier, channel_stats, count_params, finetune, predict_logits
from .splits import load_split
from .utils import set_seed
from .windows import make_windows

VARIANTS = {"bio_multi": dict(sign=False, aug=False), "bio_multi_sign": dict(sign=True, aug=False),
            "bio_full": dict(sign=True, aug=True)}
STEPS = 3
SIGN_WEIGHT = 0.5
ROOT_DIR = Path("results/E6_biossl")


def train_stats():
    """Mean/std of the raw train channels, needed to augment in raw intensity units."""
    w = make_windows(20, 3, 0, True, "clean")
    return channel_stats(w.x[np.isin(w.column("unit_id"), load_split("splits/split_v1.json")["train"])])


def augment(xb: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Normalised windows in, normalised windows out; scaling and shift act on the raw intensity."""
    n = len(xb)
    a = 0.8 + 0.4 * torch.rand(n, 1, generator=gen)
    b = (torch.rand(n, 1, generator=gen) - 0.5) * 0.2 * std[0]
    level = a * (xb[..., 0] * std[0] + mean[0]) + b
    diff = a * (xb[..., 1] * std[1] + mean[1])
    return torch.stack([(level - mean[0]) / std[0], (diff - mean[1]) / std[1]], dim=-1)


def ssl_targets(xb: torch.Tensor):
    """For states at frames 0..T-4: the next 3 frames [B, T-3, 6] and the sign of the 30-min level slope."""
    t = xb.shape[1] - STEPS
    nxt = torch.cat([xb[:, k:k + t] for k in range(1, STEPS + 1)], dim=-1)
    weights = torch.tensor([-1.5, -0.5, 0.5, 1.5])
    slope = sum(w * xb[:, k:k + t, 0] for k, w in enumerate(weights))
    return nxt, (slope > 0).float()


def pretrain_bio(net: GRUClassifier, x_train: np.ndarray, spec: dict, mean, std, epochs: int, seed: int,
                 lr: float, batch: int, max_windows: int | None, log=print) -> list:
    head_next = nn.Linear(net.gru.hidden_size, STEPS * net.n_in)
    head_sign = nn.Linear(net.gru.hidden_size, 1)
    params = list(net.gru.parameters()) + list(head_next.parameters())
    if spec["sign"]:
        params += list(head_sign.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(seed + 10_000)
    gen = torch.Generator().manual_seed(seed + 20_000)
    mean, std = torch.tensor(mean), torch.tensor(std)
    hist = []
    for ep in range(epochs):
        t0 = time.time()
        net.train()
        idx = rng.permutation(len(x_train))
        if max_windows:
            idx = idx[:max_windows]
        tot = np.zeros(2)
        for i in range(0, len(idx), batch):
            xb = torch.from_numpy(x_train[idx[i:i + batch]])
            if spec["aug"]:
                xb = augment(xb, mean, std, gen)
            nxt, sign = ssl_targets(xb)
            out, _ = net.gru(xb[:, :-STEPS])
            mse = nn.functional.mse_loss(head_next(out), nxt)
            loss, bce = mse, torch.zeros(())
            if spec["sign"]:
                bce = nn.functional.binary_cross_entropy_with_logits(head_sign(out).squeeze(-1), sign)
                loss = mse + SIGN_WEIGHT * bce
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += np.array([mse.item(), bce.item()]) * len(xb)
        hist.append(dict(mse=float(tot[0] / len(idx)), sign_bce=float(tot[1] / len(idx))))
        log(f"  pretrain epoch {ep + 1}/{epochs}  mse {hist[-1]['mse']:.4f}  sign bce {hist[-1]['sign_bce']:.4f}"
            f"  ({time.time() - t0:.1f}s)")
    return hist


def run(variant: str, seed: int, smoke: bool = False) -> None:
    t0 = time.time()
    tc = _train_cfg()
    mean, std = train_stats()
    set_seed(seed)
    x, y, mk = huh7_data(smoke=smoke)
    net = GRUClassifier(2, tc["hidden"])
    out = dict(variant=variant, spec=VARIANTS[variant], seed=seed, n_params=count_params(net), smoke=smoke)
    out["pretrain"] = pretrain_bio(net, x["train"], VARIANTS[variant], mean, std,
                                   1 if smoke else tc["pretrain_epochs"], seed, tc["lr"], 1024,
                                   None if smoke else tc["pretrain_max_windows"])
    res = finetune(net, x["train"], y["train"], x["val"], y["val"], "cpu", seed, 1 if smoke else tc["max_epochs"],
                   tc["patience"], tc["neg_frac"], tc["lr"], tc["batch_size"])
    out.update(epochs=res["epochs_run"], best_epoch=res["best_epoch"], history=res["history"])
    score = {k: predict_logits(net, x[k], "cpu") for k in ("val", "test")}
    out["val"] = val_report(y["val"], score["val"], mk["val"])
    out["runtime_sec"] = round(time.time() - t0, 1)
    d = (Path("results/_smoke/E6_biossl") if smoke else ROOT_DIR) / "variants" / variant / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    save_scores(d, y, score, mk, float(y["train"].mean()))
    (d / "val.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"  done: val macro PR-AUC {out['val']['macro_pr_auc']:.4f} [{out['runtime_sec']}s]", flush=True)


def final() -> dict:
    """Choose the variant on validation macro PR-AUC, then compute its test metrics (once).

    Variants are compared on the seeds that every variant has, so that a variant given extra seeds afterwards is
    still ranked on the same footing as the others."""
    def table(dirs):
        runs = [json.loads(p.read_text()) for p in dirs]
        pa = np.array([r["val"]["macro_pr_auc"] for r in runs])
        ra = np.array([r["val"]["macro_roc_auc"] for r in runs])
        return dict(n_seeds=len(runs), val_macro_pr_auc_mean=float(pa.mean()),
                    val_macro_pr_auc_sd=float(pa.std(ddof=1)) if len(pa) > 1 else 0.0,
                    val_macro_roc_auc_mean=float(ra.mean()),
                    val_macro_roc_auc_sd=float(ra.std(ddof=1)) if len(ra) > 1 else 0.0,
                    **{f"val_pr_auc_{m}": float(np.mean([r["val"]["per_marker"][m]["pr_auc"] for r in runs]))
                       for m in MARKERS})

    rows, found = {}, {}
    for v in VARIANTS:
        files = sorted((ROOT_DIR / "variants" / v).glob("seed*/val.json"))
        if files:
            rows[v] = table(files)
            found[v] = {p.parent.name: p for p in files}
    common = sorted(set.intersection(*(set(f) for f in found.values())))
    score = {v: table([found[v][s] for s in common])["val_macro_pr_auc_mean"] for v in found}
    best = max(score, key=score.get)
    rows["ssl_next_frame (original)"] = table(sorted(Path("results/E5_improve/variants/ssl_base")
                                                     .glob("seed*/val.json")))
    rule = f"highest mean validation macro PR-AUC over the seeds shared by all variants run ({', '.join(common)})"
    sel = dict(best=best, rule=rule, selection_scores=score, val=rows)
    (ROOT_DIR / "val_selection.json").write_text(json.dumps(sel, indent=1))
    for d in sorted((ROOT_DIR / "variants" / best).glob("seed*")):
        s = dict(np.load(d / "scores.npz"))
        seed = int(d.name[4:])
        out = _base("E6_biossl", "bio_ssl_gru", seed, variant=best,
                    note="variant chosen on validation macro PR-AUC; test metrics computed once from stored scores")
        out["test"] = _test_block(s["y_val"], s["score_val"], s["y_test"], s["score_test"], s["m_test"],
                                  float(s["base_rate"]))
        _write("E6_biossl", "bio_ssl_gru", seed, out)
    for v, r in rows.items():
        print(f"{v:28s} n={r['n_seeds']} val macro PR-AUC {r['val_macro_pr_auc_mean']:.4f} "
              f"± {r['val_macro_pr_auc_sd']:.4f}")
    print("chosen:", best)
    return sel


def main() -> None:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "final"])
    ap.add_argument("--variant", choices=sorted(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.variant, a.seed, a.smoke)
    else:
        final()


if __name__ == "__main__":
    main()
