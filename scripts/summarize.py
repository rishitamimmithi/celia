"""Aggregate results/*/*/seed*/metrics.json into results/main_table.csv and figures/gap_sweep.png.

    python scripts/summarize.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = ["roc_auc", "pr_auc", "pr_auc_lift", "bss_platt"]
SCOPES = ["pooled", "lyso", "tmrm", "ros"]
MODEL_ORDER = ["marker_prior", "slope", "lightgbm", "scratch_gru", "ssl_gru"]
# fixed colour per entity (blue, orange, aqua, magenta from the reference categorical order; prior = neutral)
COLOR = {"ssl_gru": "#257de0", "scratch_gru": "#f47230", "lightgbm": "#00b894", "slope": "#ee7fac",
         "marker_prior": "#666666"}
LABEL = {"ssl_gru": "SSL-GRU", "scratch_gru": "scratch GRU", "lightgbm": "LightGBM", "slope": "slope rule",
         "marker_prior": "marker prior"}


def collect(results_dir="results") -> pd.DataFrame:
    rows = []
    for f in sorted(Path(results_dir).glob("*/*/seed*/metrics.json")):
        if f.parts[-5] == "_smoke" or "_smoke" in f.parts:
            continue
        d = json.loads(f.read_text())
        blocks = {"pooled": d["test"]["overall"], **d["test"]["per_marker"]}
        for scope, b in blocks.items():
            rows.append(dict(experiment=d["experiment"], gap=d["gap"], model=d["model"], seed=d["seed"],
                             scope=scope, **{m: b.get(m) for m in METRICS}))
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["experiment", "gap", "model", "scope"])
    out = g.size().rename("n_seeds").to_frame()
    for m in METRICS:
        out[f"{m}_mean"] = g[m].mean()
        out[f"{m}_sd"] = g[m].std(ddof=1)
    out = out.reset_index()
    out["gap_min"] = out.gap * 10
    out["model"] = pd.Categorical(out.model, MODEL_ORDER, ordered=True)
    out["scope"] = pd.Categorical(out.scope, SCOPES, ordered=True)
    return out.sort_values(["experiment", "scope", "model"]).reset_index(drop=True)


def gap_figure(agg: pd.DataFrame, path="figures/gap_sweep.png"):
    e2 = agg[agg.experiment.str.startswith("E2_gap")]
    if e2.empty:
        return
    fig, axes = plt.subplots(len(SCOPES), 2, figsize=(10, 12), sharex=True)
    for r, scope in enumerate(SCOPES):
        for c, (m, title) in enumerate([("pr_auc_lift", "PR-AUC lift (PR-AUC / positive rate)"),
                                         ("roc_auc", "ROC-AUC")]):
            ax = axes[r, c]
            for model in MODEL_ORDER:
                d = e2[(e2.scope == scope) & (e2.model == model)].sort_values("gap_min")
                if d.empty:
                    continue
                ax.errorbar(d.gap_min, d[f"{m}_mean"], yerr=d[f"{m}_sd"].fillna(0), color=COLOR[model],
                            lw=2, marker="o", ms=7, mec="white", mew=1.5, capsize=3, elinewidth=1.2,
                            ls="--" if model == "marker_prior" else "-", label=LABEL[model])
            ax.set_title(f"{scope}: {title}", fontsize=10, loc="left", color="#191919")
            ax.grid(axis="y", color="#e7e7e7", lw=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#c2c2c2")
            ax.tick_params(colors="#666666", labelsize=9)
            ax.set_xticks(sorted(e2.gap_min.unique()))
            if m == "roc_auc":
                ax.axhline(0.5, color="#c2c2c2", lw=1)
            if r == len(SCOPES) - 1:
                ax.set_xlabel("gap between window end and prediction horizon (min)", color="#666666", fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    n = e2.groupby("experiment").n_seeds.max().to_dict()
    fig.suptitle("")
    fig.text(0.5, 0.965, f"mean ± SD over seeds (seeds per gap: {n}); clean labels, censor=True; test split",
             ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def main(results_dir="results"):
    df = collect(results_dir)
    if df.empty:
        print("no results yet")
        return
    agg = aggregate(df)
    agg.to_csv(Path(results_dir) / "main_table.csv", index=False, float_format="%.4f")
    gap_figure(agg)
    print(f"summarised {df[['experiment','model','seed']].drop_duplicates().shape[0]} runs -> "
          f"{results_dir}/main_table.csv, figures/gap_sweep.png")


if __name__ == "__main__":
    main(*sys.argv[1:2])
