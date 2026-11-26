"""Select improvement variants on VALIDATION, then evaluate only the chosen ones on test.

    python scripts/e5_select.py select            # results/E5_improve/val_selection.csv + selection.json
    python scripts/e5_select.py final --gap 0     # test metrics of the chosen variants + ensemble (gap 0)
    python scripts/e5_select.py final --gap 3     # same chosen variants, other gap (needs the variant runs at that gap)

Selection rule: highest mean (over seeds) validation macro PR-AUC (average of Lyso, TMRM, ROS) within the neural
variants and within the LightGBM variants. The ensemble is the mean of the rank-normalised scores of those two.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from celia.improve import MARKERS, VARIANTS, experiment_dir, val_report  # noqa: E402
from celia.metrics import Platt, evaluate  # noqa: E402

RES = ROOT / "results"
MODEL_KEYS = {"gru": "improved_gru", "lgbm": "improved_lgbm", "ensemble": "improved_ensemble"}


def rank_norm(s):
    return rankdata(s) / len(s)


def load_scores(gap, variant):
    out = {}
    for f in sorted((experiment_dir(gap, str(RES)) / variant).glob("seed*/scores.npz")):
        out[int(f.parent.name[4:])] = dict(np.load(f))
    return out


def ensemble_scores(a, b):
    """a, b: score dicts of one seed (same windows). Rank-normalise within each split and average."""
    assert (a["y_val"] == b["y_val"]).all() and (a["y_test"] == b["y_test"]).all()
    return dict(a, score_val=(rank_norm(a["score_val"]) + rank_norm(b["score_val"])) / 2,
                score_test=(rank_norm(a["score_test"]) + rank_norm(b["score_test"])) / 2)


def fmt(m, s, dec=3):
    return f"{m:.{dec}f} ± {0 if pd.isna(s) else s:.{dec}f}"


def select():
    rows = []
    for d in sorted((experiment_dir(0, str(RES))).glob("*/seed*/val.json")):
        j = json.loads(d.read_text())
        rows.append(dict(variant=j["variant"], kind=VARIANTS[j["variant"]]["kind"], seed=j["seed"],
                         macro_pr_auc=j["val"]["macro_pr_auc"], macro_roc_auc=j["val"]["macro_roc_auc"],
                         **{f"pr_auc_{m}": j["val"]["per_marker"][m]["pr_auc"] for m in MARKERS},
                         epochs=j.get("best_epoch")))
    df = pd.DataFrame(rows)
    sc = {v: load_scores(0, v) for v in df.variant.unique()}

    def best(kinds):
        g = df[df.kind.isin(kinds)].groupby("variant").macro_pr_auc.mean()
        return g.idxmax()
    best_gru, best_lgbm = best(["gru", "ssl"]), best(["lgb"])
    ens_rows = []
    for s in sorted(set(sc[best_gru]) & set(sc[best_lgbm])):
        e = ensemble_scores(sc[best_gru][s], sc[best_lgbm][s])
        r = val_report(e["y_val"], e["score_val"], e["m_val"])
        ens_rows.append(dict(variant="ensemble", kind="ensemble", seed=s, macro_pr_auc=r["macro_pr_auc"],
                             macro_roc_auc=r["macro_roc_auc"],
                             **{f"pr_auc_{m}": r["per_marker"][m]["pr_auc"] for m in MARKERS}))
    df = pd.concat([df, pd.DataFrame(ens_rows)], ignore_index=True)

    g = df.groupby(["variant", "kind"])
    out = g.size().rename("n_seeds").to_frame()
    for c in ["macro_pr_auc", "macro_roc_auc"] + [f"pr_auc_{m}" for m in MARKERS]:
        out[c + "_mean"], out[c + "_sd"] = g[c].mean(), g[c].std(ddof=1)
    out = out.reset_index().sort_values("macro_pr_auc_mean", ascending=False)
    out["selected"] = out.variant.map({best_gru: "best neural", best_lgbm: "best LightGBM", "ensemble": "ensemble"}).fillna("")
    human = pd.DataFrame(dict(
        variant=out.variant, kind=out.kind, n_seeds=out.n_seeds,
        val_macro_pr_auc=[fmt(m, s) for m, s in zip(out.macro_pr_auc_mean, out.macro_pr_auc_sd)],
        val_macro_roc_auc=[fmt(m, s) for m, s in zip(out.macro_roc_auc_mean, out.macro_roc_auc_sd)],
        **{f"val_pr_auc_{m}": [fmt(a, b) for a, b in zip(out[f"pr_auc_{m}_mean"], out[f"pr_auc_{m}_sd"])]
           for m in MARKERS}, selected=out.selected))
    human.to_csv(RES / "E5_improve" / "val_selection.csv", index=False, encoding="utf-8-sig")
    out.to_csv(RES / "E5_improve" / "val_selection_numeric.csv", index=False, float_format="%.5f")
    (RES / "E5_improve" / "selection.json").write_text(json.dumps(dict(
        gru=best_gru, lgbm=best_lgbm, rule="highest mean validation macro PR-AUC over seeds"), indent=1))
    print(human.to_string(index=False))
    print(f"\nbest neural: {best_gru}   best LightGBM: {best_lgbm}")


def final(gap):
    sel = json.loads((RES / "E5_improve" / "selection.json").read_text())
    exp = "E5_improve" if gap == 0 else f"E5_improve_gap{gap}"
    a, b = load_scores(gap, sel["gru"]), load_scores(gap, sel["lgbm"])
    for seed in sorted(set(a) | set(b)):
        items = []
        if seed in a:
            items.append(("gru", a[seed], True))
        if seed in b:
            items.append(("lgbm", b[seed], True))
        if seed in a and seed in b:
            items.append(("ensemble", ensemble_scores(a[seed], b[seed]), False))
        for key, sc, is_prob in items:
            platt = Platt(sc["score_val"], sc["y_val"])
            p_raw = 1 / (1 + np.exp(-sc["score_test"])) if is_prob else None
            ev = evaluate(sc["y_test"], sc["score_test"], p_raw, platt(sc["score_test"]), float(sc["base_rate"]),
                          sc["m_test"])
            vr = val_report(sc["y_val"], sc["score_val"], sc["m_val"])
            variant = sel[key] if key != "ensemble" else f"{sel['gru']}+{sel['lgbm']}"
            out = dict(experiment=exp, model=MODEL_KEYS[key], variant=variant, seed=seed, gap=gap,
                       label_policy="clean", censor=True, val=vr, test=ev,
                       note="chosen on validation macro PR-AUC; test metrics computed once from stored scores")
            d = RES / exp / MODEL_KEYS[key] / f"seed{seed}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
        print(f"gap {gap} seed {seed}: test metrics written for {[k for k, _, _ in items]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "final"])
    ap.add_argument("--gap", type=int, default=0)
    a = ap.parse_args()
    select() if a.cmd == "select" else final(a.gap)
