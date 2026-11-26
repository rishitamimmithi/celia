"""Non-neural baselines: slope rule and LightGBM on engineered features."""
from __future__ import annotations

import numpy as np

from .metrics import pr_auc

SLOPE_KS = (3, 5, 10)


def slope_scores(x: np.ndarray, k: int, sign: int) -> np.ndarray:
    """score = sign * (-mean(dx over the last k frames)); x is the raw [N, hist, 2] window array."""
    return sign * (-x[:, -k:, 1].mean(axis=1))


def fit_slope_rule(x_val: np.ndarray, y_val: np.ndarray) -> dict:
    """Choose k in {3,5,10} and the sign on validation PR-AUC."""
    best = None
    for k in SLOPE_KS:
        for sign in (1, -1):
            pa = pr_auc(y_val, slope_scores(x_val, k, sign))
            if pa is not None and (best is None or pa > best["val_pr_auc"]):
                best = dict(k=k, sign=sign, val_pr_auc=pa)
    return best


def _lin_slope(y: np.ndarray) -> np.ndarray:
    t = np.arange(y.shape[1], dtype=np.float64)
    t -= t.mean()
    return ((y - y.mean(axis=1, keepdims=True)) * t).sum(axis=1) / (t ** 2).sum()


def engineered_features(x: np.ndarray) -> np.ndarray:
    """Last level, mean, std, min, max, linear slope over last 5/10/20 frames, mean 2nd difference,
    relative change last/first. Computed on the level channel of the raw windows."""
    lv = x[:, :, 0].astype(np.float64)
    first, last = lv[:, 0], lv[:, -1]
    feats = [last, lv.mean(1), lv.std(1), lv.min(1), lv.max(1),
             _lin_slope(lv[:, -5:]), _lin_slope(lv[:, -10:]), _lin_slope(lv),
             np.diff(lv, n=2, axis=1).mean(1), (last - first) / np.maximum(np.abs(first), 1e-3)]
    return np.stack(feats, axis=1).astype(np.float32)


FEATURE_NAMES = ["last", "mean", "std", "min", "max", "slope5", "slope10", "slope20", "mean_d2", "rel_change"]


def fit_lightgbm(x_train, y_train, x_val, y_val, seed: int, neg_frac: float = 0.2, log=print) -> dict:
    """All positives + a fixed `neg_frac` sample of negatives; scale_pos_weight = neg/pos of that sample;
    early stopping on validation average precision."""
    import lightgbm as lgb

    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y_train == 1)
    neg = np.flatnonzero(y_train == 0)
    n_neg = max(1, int(round(neg_frac * len(neg))))
    idx = np.concatenate([pos, rng.choice(neg, n_neg, replace=False)])
    params = dict(objective="binary", metric="average_precision", learning_rate=0.05, num_leaves=31,
                  min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  scale_pos_weight=n_neg / max(1, len(pos)), seed=seed, verbosity=-1, deterministic=True,
                  force_row_wise=True)
    dtr = lgb.Dataset(engineered_features(x_train[idx]), y_train[idx])
    dva = lgb.Dataset(engineered_features(x_val), y_val, reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=1000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(30, verbose=False)])
    log(f"  lightgbm best iteration {booster.best_iteration}")
    return dict(booster=booster, best_iteration=int(booster.best_iteration))


def lightgbm_scores(booster, x: np.ndarray) -> np.ndarray:
    return booster.predict(engineered_features(x), raw_score=True, num_iteration=booster.best_iteration)
