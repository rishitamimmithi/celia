"""Build the result tables and result figures from results/*/*/seed*/metrics.json.

    python scripts/report.py

Writes results/per_marker_table.csv (main), results/pooled_table.csv (+ *_numeric.csv with separate mean/sd
columns), figures/per_marker_bars.png, figures/gap_sweep.png, figures/gap_sweep_per_marker.png.

Definitions (every scope = one marker, their macro-average, or pooled):
  lift = PR-AUC / that scope's own test positive rate
  BSS  = 1 - Brier(Platt-calibrated on val) / Brier(constant predictor = that scope's own test base rate)
  macro = mean over the three markers within a seed; mean/SD are then taken across seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MARKERS = ["lyso", "tmrm", "ros"]
MARKER_NAME = {"lyso": "Lyso", "tmrm": "TMRM", "ros": "ROS", "macro": "Macro-avg", "pooled": "Pooled"}
METRICS = ["roc_auc", "pr_auc", "lift", "bss"]
METRIC_NAME = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "lift": "PR-AUC lift", "bss": "Brier skill score"}
MODEL_ORDER = ["marker_prior", "slope", "lightgbm", "scratch_gru", "ssl_gru", "improved_lgbm", "improved_gru",
               "improved_ensemble", "stacked_fusion", "ssl_gru_int8", "selective_ssm", "bio_ssl_gru", "ode_rnn"]
LABEL = {"ssl_gru": "SSL-GRU", "scratch_gru": "Scratch GRU", "lightgbm": "LightGBM", "slope": "Slope rule",
         "marker_prior": "Marker prior", "improved_lgbm": "LightGBM (improved)", "improved_gru": "GRU (improved)",
         "improved_ensemble": "Ensemble (improved)", "stacked_fusion": "Stacked fusion (logistic)",
         "ssl_gru_int8": "SSL-GRU, INT8", "selective_ssm": "Selective-SSM (Mamba-style, not official Mamba-2)",
         "bio_ssl_gru": "Bio-informed SSL-GRU", "ode_rnn": "ODE-RNN (continuous-time GRU)"}
# fixed colour per model (reference categorical order: blue, orange, aqua, magenta; prior = neutral grey)
COLOR = {"ssl_gru": "#257de0", "scratch_gru": "#f47230", "lightgbm": "#00b894", "slope": "#ee7fac",
         "marker_prior": "#8a8a8a", "improved_lgbm": "#006b55", "improved_gru": "#0b3d91",
         "improved_ensemble": "#7a3db8", "stacked_fusion": "#b8338a", "ssl_gru_int8": "#7fb2ee",
         "selective_ssm": "#c99700", "bio_ssl_gru": "#12355b", "ode_rnn": "#a0522d"}
INK, INK2, GRID, AXIS = "#191919", "#444444", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({"font.family": "sans-serif", "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "figure.facecolor": "white", "axes.facecolor": "white"})


def _block(b):
    r = b["pos_rate"]
    return dict(roc_auc=b["roc_auc"], pr_auc=b["pr_auc"], lift=b["pr_auc"] / r,
                bss=1 - b["brier_platt"] / (r * (1 - r)), pos_rate=r)


def collect(results_dir="results") -> pd.DataFrame:
    rows = []
    for f in sorted(Path(results_dir).glob("*/*/seed*/metrics.json")):
        if "_smoke" in f.parts:
            continue
        d = json.loads(f.read_text())
        base = dict(experiment=d["experiment"], gap=d["gap"], gap_min=d["gap"] * 10, policy=d["label_policy"],
                    model=d["model"], seed=d["seed"])
        per = {m: _block(d["test"]["per_marker"][m]) for m in MARKERS}
        for m in MARKERS:
            rows.append({**base, "scope": m, **per[m]})
        rows.append({**base, "scope": "macro",
                     **{k: float(np.mean([per[m][k] for m in MARKERS])) for k in METRICS + ["pos_rate"]}})
        rows.append({**base, "scope": "pooled", **_block(d["test"]["overall"])})
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["experiment", "gap", "gap_min", "policy", "model", "scope"], observed=True)
    out = g.size().rename("n_seeds").to_frame()
    for m in METRICS:
        out[f"{m}_mean"] = g[m].mean()
        out[f"{m}_sd"] = g[m].std(ddof=1)
    out = out.reset_index()
    out["model"] = pd.Categorical(out.model, MODEL_ORDER, ordered=True)
    out["policy_order"] = (out.policy == "old").astype(int)
    return out.sort_values(["policy_order", "gap_min", "model"]).reset_index(drop=True)


def _fmt(mean, sd, n, metric):
    dec = 2 if metric == "lift" else 3
    if pd.isna(mean):
        return ""
    if n > 1:
        return f"{mean:.{dec}f} ± {0 if pd.isna(sd) else sd:.{dec}f}"
    return f"{mean:.{dec}f}"


def _wide(agg, scopes, numeric):
    rows = []
    for (exp, gap_min, policy, model), g in agg.groupby(["experiment", "gap_min", "policy", "model"],
                                                          observed=True, sort=False):
        row = dict(experiment=exp, gap_min=gap_min, label_policy=policy, model=model,
                   n_seeds=int(g.n_seeds.max()))
        for s in scopes:
            r = g[g.scope == s]
            if r.empty:
                continue
            r = r.iloc[0]
            for m in METRICS:
                if numeric:
                    row[f"{m}_{s}_mean"], row[f"{m}_{s}_sd"] = r[f"{m}_mean"], r[f"{m}_sd"]
                else:
                    row[f"{m}_{s}"] = _fmt(r[f"{m}_mean"], r[f"{m}_sd"], r.n_seeds, m)
        rows.append(row)
    return pd.DataFrame(rows)


def write_tables(agg, results_dir="results"):
    rd = Path(results_dir)
    per = ["lyso", "tmrm", "ros", "macro"]
    _wide(agg, per, False).to_csv(rd / "per_marker_table.csv", index=False, encoding="utf-8-sig")
    _wide(agg, per, True).to_csv(rd / "per_marker_table_numeric.csv", index=False, float_format="%.5f")
    p = _wide(agg, ["pooled"], False)
    p.insert(4, "reference_row", p.model == "marker_prior")
    p.to_csv(rd / "pooled_table.csv", index=False, encoding="utf-8-sig")
    _wide(agg, ["pooled"], True).to_csv(rd / "pooled_table_numeric.csv", index=False, float_format="%.5f")


def _style(ax, ygrid=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)


def _legend(fig, handles, labels):
    fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 5), frameon=False, fontsize=15,
               handlelength=1.6, columnspacing=1.6)


def fig_bars(agg, path="figures/per_marker_bars.png"):
    d = agg[agg.experiment.isin(["E2_gap0", "E5_improve"])]
    if d.empty:
        return
    models = [m for m in MODEL_ORDER if m in set(d.model)]
    fig, ax = plt.subplots(figsize=(15, 7.5), layout="constrained")
    w = 0.8 / max(1, len([m for m in MODEL_ORDER if m in set(d.model)])) - 0.012
    for i, m in enumerate(models):
        xs, ys, es = [], [], []
        for j, mk in enumerate(MARKERS):
            r = d[(d.model == m) & (d.scope == mk)]
            if r.empty:
                continue
            r = r.iloc[0]
            xs.append(j + (i - (len(models) - 1) / 2) * (w + 0.012))
            ys.append(r.roc_auc_mean)
            es.append(0 if pd.isna(r.roc_auc_sd) else r.roc_auc_sd)
        ax.bar(xs, ys, width=w, color=COLOR[m], label=LABEL[m], edgecolor="white", linewidth=1.5, zorder=2)
        ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=INK, elinewidth=1.4, capsize=3, zorder=3)
        for x, y, e in zip(xs, ys, es):
            ax.text(x, y + e + 0.012, f"{y:.3f}", ha="center", va="bottom", fontsize=10.5, color=INK,
                    rotation=90)
    ax.axhline(0.5, color=INK, ls="--", lw=1.6, zorder=1)
    ax.set_xticks(range(3), [MARKER_NAME[m] for m in MARKERS])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Test ROC-AUC (gap 0)")
    ax.set_xlim(-0.55, 2.55)
    _style(ax)
    h, l = ax.get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=INK, ls="--", lw=1.6))
    l.append("Chance (0.5)")
    _legend(fig, h, l)
    n = int(d.n_seeds.max())
    ax.set_xlabel(f"Bars: mean over seeds; whiskers: SD (up to {n} seeds)", fontsize=12.5)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _lines(ax, agg, scope, metric, models):
    for m in models:
        d = agg[(agg.model == m) & (agg.scope == scope) & agg.experiment.str.startswith(("E2_gap", "E5_improve"))]
        d = d.sort_values("gap_min")
        if d.empty:
            continue
        ax.errorbar(d.gap_min, d[f"{metric}_mean"], yerr=d[f"{metric}_sd"].fillna(0), color=COLOR[m], lw=2.8,
                    marker="o", ms=9, mec="white", mew=1.6, capsize=4, elinewidth=1.5,
                    ls="--" if m == "marker_prior" else "-", label=LABEL[m])
    ax.set_xticks([0, 30, 60])
    ax.set_xlim(-5, 65)
    ax.set_xlabel("Gap before the 30-min prediction horizon (min)")
    _style(ax)


def fig_sweeps(agg, path1="figures/gap_sweep.png", path2="figures/gap_sweep_per_marker.png"):
    e2 = agg[agg.experiment.str.startswith(("E2_gap", "E5_improve"))]
    if e2.empty:
        return
    models = [m for m in MODEL_ORDER if m in set(e2.model)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), layout="constrained")
    for ax, (metric, ttl) in zip(axes, [("roc_auc", "Macro-average ROC-AUC"), ("lift", "Macro-average PR-AUC lift")]):
        _lines(ax, e2, "macro", metric, models)
        ax.set_title(ttl, loc="left")
        ax.set_ylabel(METRIC_NAME[metric])
        ax.axhline(0.5 if metric == "roc_auc" else 1.0, color=INK2, lw=1.2, ls=":")
    _legend(fig, *axes[0].get_legend_handles_labels())
    fig.savefig(path1, dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout="constrained", sharex=True)
    for c, mk in enumerate(MARKERS):
        for r, metric in enumerate(["roc_auc", "lift"]):
            ax = axes[r, c]
            _lines(ax, e2, mk, metric, models)
            ax.set_title(f"{MARKER_NAME[mk]}", loc="left")
            ax.set_ylabel(METRIC_NAME[metric] if c == 0 else "")
            ax.axhline(0.5 if metric == "roc_auc" else 1.0, color=INK2, lw=1.2, ls=":")
            if r == 0:
                ax.set_xlabel("")
    _legend(fig, *axes[0, 0].get_legend_handles_labels())
    fig.savefig(path2, dpi=300)
    plt.close(fig)


def main(results_dir="results"):
    df = collect(results_dir)
    if df.empty:
        print("no results yet")
        return
    agg = aggregate(df)
    write_tables(agg, results_dir)
    Path("figures").mkdir(exist_ok=True)
    fig_bars(agg)
    fig_sweeps(agg)
    runs = df[["experiment", "model", "seed"]].drop_duplicates().shape[0]
    print(f"report: {runs} runs -> {results_dir}/per_marker_table.csv, pooled_table.csv, figures/*.png")


if __name__ == "__main__":
    main(*sys.argv[1:2])
