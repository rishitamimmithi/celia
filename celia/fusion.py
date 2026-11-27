"""Learned (stacked) fusion of the improved LightGBM and the SSL-GRU.

    python -m celia.fusion

One logistic regression per marker (so the marker enters as a separate model; a one-hot column would be constant
inside each) on the two raw scores, standardised on validation. Everything is fitted on VALIDATION windows: the
regularisation C is chosen by 5-fold cross-validation grouped by experimental unit, the final regressions are
refitted on all validation windows, and test is scored once. Seeds pair LightGBM seed s with SSL-GRU seed s.
The base models were early-stopped on the same validation units, so the validation numbers lean optimistic.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .e6 import _base, _test_block, _write
from .improve import MARKERS, val_report
from .metrics import pr_auc
from .splits import load_split
from .windows import make_windows

C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
BASES = ("lgb_rich_z_marker", "ssl_base")
SRC = Path("results/E5_improve/variants")


def val_units() -> tuple[np.ndarray, np.ndarray]:
    """Unit id and label of every validation window, in the order of the stored scores."""
    w = make_windows(20, 3, 0, True, "clean")
    unit = w.column("unit_id")
    idx = np.flatnonzero(np.isin(unit, load_split("splits/split_v1.json")["val"]))
    return unit[idx].astype("U40"), w.y[idx]


def main() -> None:
    units, y_ref = val_units()
    summary = []
    for seed in (0, 1, 2):
        s = [dict(np.load(SRC / b / f"seed{seed}" / "scores.npz")) for b in BASES]
        y_val, y_test, m_val, m_test = (s[0][k] for k in ("y_val", "y_test", "m_val", "m_test"))
        assert (y_val == y_ref).all() and (s[1]["y_val"] == y_val).all() and (s[1]["y_test"] == y_test).all()
        f_val = np.stack([d["score_val"] for d in s], axis=1).astype(np.float64)
        f_test = np.stack([d["score_test"] for d in s], axis=1).astype(np.float64)
        mu, sd = f_val.mean(0), f_val.std(0)
        f_val, f_test = (f_val - mu) / sd, (f_test - mu) / sd
        oof, p_val, p_test = np.zeros(len(y_val)), np.zeros(len(y_val)), np.zeros(len(y_test))
        info = {}
        for m in MARKERS:
            v, t = m_val == m, m_test == m
            folds = list(GroupKFold(5).split(f_val[v], y_val[v], units[v]))
            cv = {}
            for c in C_GRID:
                pred = np.zeros(v.sum())
                for tr, te in folds:
                    lr = LogisticRegression(C=c, max_iter=2000).fit(f_val[v][tr], y_val[v][tr])
                    pred[te] = lr.predict_proba(f_val[v][te])[:, 1]
                cv[c] = (pr_auc(y_val[v], pred), pred)
            c = max(cv, key=lambda k: cv[k][0])
            oof[v] = cv[c][1]
            lr = LogisticRegression(C=c, max_iter=2000).fit(f_val[v], y_val[v])
            p_val[v], p_test[t] = lr.predict_proba(f_val[v])[:, 1], lr.predict_proba(f_test[t])[:, 1]
            info[m] = dict(C=c, coef_lgbm=float(lr.coef_[0, 0]), coef_ssl_gru=float(lr.coef_[0, 1]),
                           intercept=float(lr.intercept_[0]), cv_pr_auc=float(cv[c][0]))
        # scores are logits of the stacked probability, comparable across markers
        logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))  # noqa: E731
        z_val, z_test = logit(p_val), logit(p_test)
        out = _base("E6_fusion", "stacked_fusion", seed, bases=list(BASES), per_marker_fit=info,
                    note="fitted on validation only; test scored once")
        out["val_out_of_fold"] = val_report(y_val, logit(oof), m_val)
        out["test"] = _test_block(y_val, z_val, y_test, z_test, m_test, float(s[0]["base_rate"]))
        _write("E6_fusion", "stacked_fusion", seed, out)
        summary.append(out["val_out_of_fold"]["macro_pr_auc"])
        print(f"seed {seed}: C {[info[m]['C'] for m in MARKERS]}  coefficients (lgbm, ssl) "
              f"{[(round(info[m]['coef_lgbm'], 2), round(info[m]['coef_ssl_gru'], 2)) for m in MARKERS]}")
    print(f"out-of-fold validation macro PR-AUC {np.mean(summary):.4f} ± {np.std(summary, ddof=1):.4f}")
    Path("results/E6_fusion/summary.json").write_text(json.dumps(dict(val_oof_macro_pr_auc=summary), indent=1))


if __name__ == "__main__":
    main()
