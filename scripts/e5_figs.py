"""figures/improvement_bars.png: validation macro PR-AUC of every variant (left) and test per-marker ROC-AUC of the
original baselines vs the variants chosen on validation (right).

    python scripts/e5_figs.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import report  # noqa: E402

KIND_COLOR = {"gru": "#f47230", "ssl": "#257de0", "lgb": "#00b894", "ensemble": "#7a3db8"}
KIND_LABEL = {"gru": "Scratch GRU variants", "ssl": "SSL-GRU variants", "lgb": "LightGBM variants",
              "ensemble": "Ensemble (rank average)"}


def main(path="figures/improvement_bars.png"):
    sel = pd.read_csv("results/E5_improve/val_selection_numeric.csv").sort_values("macro_pr_auc_mean")
    agg = report.aggregate(report.collect())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(21, 9), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.25]))
    y = np.arange(len(sel))
    for i, r in enumerate(sel.itertuples()):
        edge = report.INK if isinstance(r.selected, str) and r.selected else "white"
        a1.barh(i, r.macro_pr_auc_mean, xerr=0 if pd.isna(r.macro_pr_auc_sd) else r.macro_pr_auc_sd,
                color=KIND_COLOR[r.kind], edgecolor=edge, linewidth=2.2 if edge != "white" else 1.2, height=0.7,
                error_kw=dict(ecolor=report.INK, elinewidth=1.4, capsize=3), zorder=2)
        a1.text(r.macro_pr_auc_mean + (0 if pd.isna(r.macro_pr_auc_sd) else r.macro_pr_auc_sd) + 0.002, i,
                f"{r.macro_pr_auc_mean:.3f}", va="center", fontsize=12, color=report.INK)
    a1.set_yticks(y, list(sel.variant))
    a1.set_xlabel("Validation macro PR-AUC (mean over seeds, whiskers SD)")
    a1.set_xlim(0, sel.macro_pr_auc_mean.max() * 1.6)
    report._style(a1, ygrid=False)
    a1.grid(axis="x", color=report.GRID, lw=1)
    a1.set_title("Selection on validation (outlined = chosen)", loc="left")
    h = [plt.Rectangle((0, 0), 1, 1, color=KIND_COLOR[k]) for k in KIND_COLOR if k in set(sel.kind)]
    a1.legend(h, [KIND_LABEL[k] for k in KIND_COLOR if k in set(sel.kind)], loc="lower right", frameon=False,
              fontsize=12)

    d = agg[agg.experiment.isin(["E2_gap0", "E5_improve"])]
    models = [m for m in ["lightgbm", "scratch_gru", "ssl_gru", "improved_lgbm", "improved_gru", "improved_ensemble"]
              if m in set(d.model)]
    w = 0.8 / len(models) - 0.012
    for i, m in enumerate(models):
        xs, ys, es = [], [], []
        for j, mk in enumerate(report.MARKERS + ["macro"]):
            r = d[(d.model == m) & (d.scope == mk)]
            if r.empty:
                continue
            r = r.iloc[0]
            xs.append(j + (i - (len(models) - 1) / 2) * (w + 0.012))
            ys.append(r.roc_auc_mean)
            es.append(0 if pd.isna(r.roc_auc_sd) else r.roc_auc_sd)
        a2.bar(xs, ys, width=w, color=report.COLOR[m], label=report.LABEL[m], edgecolor="white", linewidth=1.5, zorder=2)
        a2.errorbar(xs, ys, yerr=es, fmt="none", ecolor=report.INK, elinewidth=1.3, capsize=3, zorder=3)
        for x, yv, e in zip(xs, ys, es):
            a2.text(x, yv + e + 0.01, f"{yv:.3f}", ha="center", va="bottom", fontsize=10.5, rotation=90)
    a2.axhline(0.5, color=report.INK, ls="--", lw=1.5, zorder=1)
    a2.set_xticks(range(4), ["Lyso", "TMRM", "ROS", "Macro-avg"])
    a2.set_ylim(0, 1.0)
    a2.set_ylabel("Test ROC-AUC (gap 0)")
    a2.set_title("Test: original baselines vs variants chosen on validation", loc="left")
    report._style(a2)
    h, l = a2.get_legend_handles_labels()
    a2.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.07))
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
