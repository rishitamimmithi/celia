"""Evaluation metrics: ranking metrics, Brier (raw and Platt-calibrated on val) and per-marker breakdown."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


def _safe(fn, y, s):
    return float(fn(y, s)) if 0 < y.sum() < len(y) else None


def pr_auc(y, s):
    return _safe(average_precision_score, y, s)


def roc_auc(y, s):
    return _safe(roc_auc_score, y, s)


class Platt:
    """Logistic calibration p = sigmoid(a * z + b) of a 1-D score z, fitted on validation only."""

    def __init__(self, score_val: np.ndarray, y_val: np.ndarray):
        self.mu, self.sd = float(score_val.mean()), float(score_val.std()) or 1.0
        self.lr = LogisticRegression(C=1e6, max_iter=1000)
        self.lr.fit(((score_val - self.mu) / self.sd)[:, None], y_val)

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(((z - self.mu) / self.sd)[:, None])[:, 1]


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - y) ** 2))


def evaluate(y, score, p_raw, p_cal, base_rate: float, markers: np.ndarray) -> dict:
    """Metrics on one evaluation set. p_raw may be None (scores that are not probabilities)."""
    y = np.asarray(y)
    rate = float(y.mean())
    ref = brier(y, np.full(len(y), base_rate))

    def block(m):
        yy = y[m]
        pa = pr_auc(yy, score[m])
        r = float(yy.mean()) if len(yy) else None
        out = dict(n_windows=int(m.sum()), n_pos=int(yy.sum()), pos_rate=r, roc_auc=roc_auc(yy, score[m]),
                   pr_auc=pa, pr_auc_lift=(pa / r if pa is not None and r else None))
        if len(yy):
            out["brier_platt"] = brier(yy, p_cal[m])
            out["brier_ref"] = brier(yy, np.full(len(yy), base_rate))
            out["bss_platt"] = 1 - out["brier_platt"] / out["brier_ref"]
            if p_raw is not None:
                out["brier_raw"] = brier(yy, p_raw[m])
        return out

    allm = np.ones(len(y), dtype=bool)
    res = block(allm)
    res["bss_raw"] = (1 - res["brier_raw"] / res["brier_ref"]) if "brier_raw" in res else None
    per_marker = {str(k): block(markers == k) for k in sorted(set(markers.tolist()))}
    return dict(overall=res, per_marker=per_marker, base_rate_used=base_rate, brier_constant=ref)
