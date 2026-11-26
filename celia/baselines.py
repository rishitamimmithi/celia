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


def _block_v2(lv: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """17 features of one level channel: the 10 above plus slope over the last 3 frames, last - min,
    max - last, last / first, std of the differences (whole window and last 5), frames since the maximum."""
    lv = lv.astype(np.float64)
    dx = dx.astype(np.float64)
    first, last = lv[:, 0], lv[:, -1]
    safe_first = np.where(np.abs(first) < 1e-3, 1e-3, first)
    feats = [last, lv.mean(1), lv.std(1), lv.min(1), lv.max(1),
             _lin_slope(lv[:, -5:]), _lin_slope(lv[:, -10:]), _lin_slope(lv),
             np.diff(lv, n=2, axis=1).mean(1), (last - first) / np.maximum(np.abs(first), 1e-3),
             _lin_slope(lv[:, -3:]), last - lv.min(1), lv.max(1) - last, last / safe_first,
             dx.std(1), dx[:, -5:].std(1), (lv.shape[1] - 1 - lv.argmax(1)).astype(np.float64)]
    return np.stack(feats, axis=1)


def window_z(x: np.ndarray, floor: float) -> np.ndarray:
    """Per-window z-score of the level channel; the difference channel is divided by the same window std
    (the window std is floored so that nearly flat windows do not blow up)."""
    lv = x[:, :, 0].astype(np.float64)
    sd = np.maximum(lv.std(1, keepdims=True), floor)
    return np.stack([(lv - lv.mean(1, keepdims=True)) / sd, x[:, :, 1] / sd], axis=-1).astype(np.float32)


def features_v2(x: np.ndarray, z_floor: float | None = None, marker: np.ndarray | None = None) -> np.ndarray:
    """Richer LightGBM features on the raw level, optionally also on the window-z-scored level, optionally with
    the marker index (0/1/2) as the last column."""
    parts = [_block_v2(x[:, :, 0], x[:, :, 1])]
    if z_floor is not None:
        xz = window_z(x, z_floor)
        parts.append(_block_v2(xz[:, :, 0], xz[:, :, 1]))
    if marker is not None:
        parts.append(marker[:, None].astype(np.float64))
    return np.concatenate(parts, axis=1).astype(np.float32)


def fit_lightgbm_feats(f_train, y_train, f_val, y_val, seed: int, neg_frac: float = 0.2, cat_last: bool = False,
                       num_threads: int = 4, log=print) -> dict:
    """Same sampling and early stopping as fit_lightgbm, on precomputed feature matrices; cat_last treats the
    last column as a categorical feature."""
    import lightgbm as lgb

    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y_train == 1)
    neg = np.flatnonzero(y_train == 0)
    n_neg = max(1, int(round(neg_frac * len(neg))))
    idx = np.concatenate([pos, rng.choice(neg, n_neg, replace=False)])
    params = dict(objective="binary", metric="average_precision", learning_rate=0.05, num_leaves=31,
                  min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  scale_pos_weight=n_neg / max(1, len(pos)), seed=seed, verbosity=-1, deterministic=True,
                  force_row_wise=True, num_threads=num_threads)
    cat = [f_train.shape[1] - 1] if cat_last else "auto"
    dtr = lgb.Dataset(f_train[idx], y_train[idx], categorical_feature=cat)
    dva = lgb.Dataset(f_val, y_val, reference=dtr, categorical_feature=cat)
    booster = lgb.train(params, dtr, num_boost_round=1000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(30, verbose=False)])
    log(f"  lightgbm best iteration {booster.best_iteration}")
    return dict(booster=booster, best_iteration=int(booster.best_iteration))


def lightgbm_scores(booster, x: np.ndarray) -> np.ndarray:
    return booster.predict(engineered_features(x), raw_score=True, num_iteration=booster.best_iteration)
