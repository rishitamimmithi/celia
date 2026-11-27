"""Tables, figures and the status section of the multi-cell-line / new-model round.

    python scripts/e6_report.py      # figures/a549_transfer.png, figures/future_work_results.png, CSV tables

`future_work_section` is also called by scripts/make_summary.py. Every number is read from results files.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import report  # noqa: E402

MARKERS = report.MARKERS
SCOPES = MARKERS + ["macro"]
NAME = report.MARKER_NAME
LABEL = report.LABEL
A549_MODELS = ["improved_lgbm", "ssl_gru", "scratch_gru"]
# where each model's Huh7 -> Huh7 result lives
HUH7 = {"improved_lgbm": "E5_improve", "ssl_gru": "E2_gap0", "scratch_gru": "E2_gap0", "lightgbm": "E2_gap0",
        "improved_ensemble": "E5_improve", "stacked_fusion": "E6_fusion", "ssl_gru_int8": "E6_edge",
        "selective_ssm": "E6_ssm", "bio_ssl_gru": "E6_biossl", "ode_rnn": "E6_ode"}


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def runs(exp, model, key="test"):
    """Per-seed rows (seed, scope, roc_auc, pr_auc, lift) of one experiment/model."""
    rows = []
    for f in sorted(Path("results").glob(f"{exp}/{model}/seed*/metrics.json")):
        d = json.loads(f.read_text())
        per = d[key]["per_marker"]
        vals = {m: dict(roc_auc=per[m]["roc_auc"], pr_auc=per[m]["pr_auc"], lift=per[m]["pr_auc_lift"],
                        pos_rate=per[m]["pos_rate"]) for m in MARKERS}
        vals["macro"] = {k: float(np.mean([vals[m][k] for m in MARKERS])) for k in vals[MARKERS[0]]}
        rows += [dict(seed=d["seed"], scope=s, **vals[s]) for s in SCOPES]
    return pd.DataFrame(rows)


def stat(exp, model, scope, metric, key="test"):
    """(mean, sd, n_seeds) or None."""
    r = runs(exp, model, key)
    if r.empty:
        return None
    v = r[r.scope == scope][metric]
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, int(len(v))


def txt(s, dec=3):
    if s is None:
        return "n/a"
    return f"{s[0]:.{dec}f} ± {s[1]:.{dec}f}" if s[2] > 1 else f"{s[0]:.{dec}f}"


def versus(a, b, name_a, name_b, dec=3):
    """'comparable' when the difference is within the larger seed SD; no significance is claimed."""
    if a is None or b is None:
        return "n/a"
    d, thr = a[0] - b[0], max(a[1], b[1])
    if abs(d) <= thr:
        return f"comparable to {name_b} (Δ {d:+.{dec}f}, seed SD {thr:.{dec}f})"
    if abs(d) <= 1.2 * thr:
        return (f"only marginally {'above' if d > 0 else 'below'} {name_b} (Δ {d:+.4f}, about one seed SD "
                f"{thr:.4f}): treat as comparable")
    return f"{'higher' if d > 0 else 'lower'} than {name_b} (Δ {d:+.{dec}f}, seed SD {thr:.{dec}f})"


# ------------------------------------------------------------------ tables and figures

SETTINGS = [("Huh7 → Huh7", None, "test"), ("Huh7 → A549 (all windows)", "E6_a549_transfer", "test"),
            ("Huh7 → A549 (A549 test units)", "E6_a549_transfer", "test_a549_test_units"),
            ("A549 → A549 (A549 test units)", "E6_a549_ref", "test")]


def a549_table() -> pd.DataFrame:
    rows = []
    for m in A549_MODELS:
        for name, exp, key in SETTINGS:
            e = exp or HUH7[m]
            if runs(e, m, key).empty:
                continue
            row = dict(model=LABEL[m], setting=name, n_seeds=stat(e, m, "macro", "roc_auc", key)[2])
            for s in SCOPES:
                for metric in ["roc_auc", "pr_auc", "lift", "pos_rate"]:
                    row[f"{metric}_{s}"] = txt(stat(e, m, s, metric, key), {"lift": 2, "pos_rate": 4}.get(metric, 3))
            rows.append(row)
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv("results/E6_a549_transfer/a549_table.csv", index=False, encoding="utf-8-sig")
    return t


def retrain_check() -> None:
    """The Huh7 weights were not stored originally; compare the recreated runs with the original ones."""
    rows = []
    for v in ["lgb_rich_z_marker", "ssl_base", "gru_base"]:
        for s in (0, 1, 2):
            a = read(f"data/cache/e6_huh7/E5_improve/variants/{v}/seed{s}/val.json")
            b = read(f"results/E5_improve/variants/{v}/seed{s}/val.json")
            if a and b:
                rows.append(dict(variant=v, seed=s, val_macro_pr_auc_original=b["val"]["macro_pr_auc"],
                                 val_macro_pr_auc_recreated=a["val"]["macro_pr_auc"],
                                 difference=a["val"]["macro_pr_auc"] - b["val"]["macro_pr_auc"]))
    if rows:
        pd.DataFrame(rows).to_csv("results/E6_a549_transfer/huh7_retrain_check.csv", index=False,
                                  float_format="%.6f")


def fig_a549(path="figures/a549_transfer.png"):
    series = [("Huh7 → A549 (all windows)", "E6_a549_transfer", "#f47230"),
              ("A549 → A549 (test units)", "E6_a549_ref", "#257de0")]
    if all(runs(e, "improved_lgbm").empty for _, e, _ in series):
        return
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), layout="constrained", sharey="row")
    w = 0.38
    for c, m in enumerate(A549_MODELS):
        for r, (metric, ylab, chance, dec) in enumerate([("roc_auc", "ROC-AUC", 0.5, 3),
                                                         ("lift", "PR-AUC lift", 1.0, 2)]):
            ax = axes[r, c]
            for i, (lab, exp, colour) in enumerate(series):
                for j, s in enumerate(SCOPES):
                    v = stat(exp, m, s, metric)
                    if v is None:
                        continue
                    x = j + (i - 0.5) * (w + 0.02)
                    ax.bar(x, v[0], width=w, color=colour, edgecolor="white", lw=1.5, zorder=2,
                           label=lab if j == 0 else None)
                    ax.errorbar(x, v[0], yerr=v[1], fmt="none", ecolor=report.INK, elinewidth=1.4, capsize=3,
                                zorder=3)
                    ax.annotate(f"{v[0]:.{dec}f}", (x, v[0] + v[1]), xytext=(0, 4), textcoords="offset points",
                                ha="center", va="bottom", fontsize=11)
            for j, s in enumerate(SCOPES):
                v = stat("E6_a549_transfer", m, s, metric, "test_a549_test_units")
                if v is not None:
                    ax.plot(j - 0.5 * (w + 0.02), v[0], "D", ms=8, mfc="white", mec=report.INK, mew=1.6, zorder=4,
                            label="Huh7 → A549, same test units" if j == 0 else None)
            ax.axhline(chance, color=report.INK, ls="--", lw=1.4, zorder=1)
            ax.set_xticks(range(4), [NAME[s] for s in SCOPES])
            if r == 0:
                n = [stat(e, m, "macro", "roc_auc") for _, e, _ in series]
                counts = [v[2] if v else 0 for v in n]
                ax.set_title(f"{LABEL[m]}  (seeds: transfer {counts[0]}, A549-trained {counts[1]})", loc="left",
                             fontsize=14)
                ax.set_ylim(0, 1.0)
            else:
                ax.margins(y=0.14)
            if c == 0:
                ax.set_ylabel(ylab)
            report._style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=report.INK, ls="--", lw=1.4))
    l.append("Chance (ROC 0.5, lift 1)")
    fig.legend(h, l, loc="outside upper center", ncol=4, frameon=False, fontsize=14)
    fig.savefig(path, dpi=250)
    plt.close(fig)
    print("saved", path)


def result_rows():
    """Every model of this round plus the Huh7 reference models, grouped by evaluation setting."""
    huh = ["lightgbm", "scratch_gru", "ssl_gru", "improved_lgbm", "improved_ensemble", "stacked_fusion",
           "ssl_gru_int8", "bio_ssl_gru", "selective_ssm", "ode_rnn"]
    groups = [("Huh7 test (train Huh7)", [(m, HUH7[m]) for m in huh], "#257de0"),
              ("A549, all windows (train Huh7)", [(m, "E6_a549_transfer") for m in A549_MODELS], "#f47230"),
              ("A549 test units (train A549)", [(m, "E6_a549_ref") for m in A549_MODELS], "#00b894")]
    for title, items, colour in groups:
        rows = [(m, stat(e, m, "macro", "roc_auc"), stat(e, m, "macro", "lift")) for m, e in items]
        rows = [r for r in rows if r[1] is not None]
        if rows:
            yield title, rows, colour


def fig_all(path="figures/future_work_results.png"):
    groups = list(result_rows())
    if not groups:
        return
    labels, ys, data, colours, heads = [], [], [], [], []
    y = 0.0
    for title, rows, colour in groups:
        heads.append((y, title))
        y += 1
        for m, roc, lift in rows:
            n = f" (n={roc[2]})" if roc[2] != 3 else ""
            labels.append(LABEL[m].replace(" (Mamba-style, not official Mamba-2)",
                                           "\n(Mamba-style, not official Mamba-2)") + n)
            ys.append(y)
            data.append((roc, lift))
            colours.append(colour)
            y += 1
        y += 0.3
    fig, axes = plt.subplots(1, 2, figsize=(19, 0.5 * y + 2.2), layout="constrained", sharey=True)
    for k, (ax, ttl, chance, dec) in enumerate(zip(axes, ["Macro-average ROC-AUC", "Macro-average PR-AUC lift"],
                                                   [0.5, 1.0], [3, 2])):
        vals = [d[k] for d in data]
        ax.barh(ys, [v[0] for v in vals], height=0.72, color=colours, edgecolor="white", lw=1.2, zorder=2)
        ax.errorbar([v[0] for v in vals], ys, xerr=[v[1] for v in vals], fmt="none", ecolor=report.INK,
                    elinewidth=1.4, capsize=3, zorder=3)
        for yy, v in zip(ys, vals):
            ax.annotate(txt(v, dec), (v[0] + v[1], yy), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=11.5)
        ax.axvline(chance, color=report.INK, ls="--", lw=1.4, zorder=1)
        ax.set_xlim(0, max(v[0] + v[1] for v in vals) * 1.22)
        ax.set_title(ttl, loc="left")
        report._style(ax, ygrid=False)
        ax.grid(axis="x", color=report.GRID, lw=1)
    axes[0].set_yticks(ys, labels, fontsize=12.5)
    for yy, title in heads:
        for ax in axes:
            ax.text(0.01, yy + 0.1, title if ax is axes[0] else "", transform=ax.get_yaxis_transform(),
                    fontsize=13.5, fontweight="bold", va="center", zorder=5)
    axes[0].set_ylim(y - 0.5, -0.5)
    fig.supxlabel("Whiskers: SD over seeds (3 unless noted). Test sets differ between the three groups; lift is "
                  "relative to each set's own positive rate. Dashed line: chance.", fontsize=12.5)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print("saved", path)


# ------------------------------------------------------------------ SUMMARY.md section

def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _status(n, planned):
    return "Done" if n >= planned else ("Partly" if n else "Not done")


def fusion_validation() -> str:
    """Validation macro PR-AUC (the selection metric): stacked (out of fold) against LightGBM alone."""
    s = [read(f)["val_out_of_fold"]["macro_pr_auc"] for f in
         sorted(Path("results/E6_fusion/stacked_fusion").glob("seed*/metrics.json"))]
    l = [read(f)["val"]["macro_pr_auc"] for f in
         sorted(Path("results/E5_improve/improved_lgbm").glob("seed*/metrics.json"))]
    if not s or not l:
        return ""
    a = (float(np.mean(s)), float(np.std(s, ddof=1)), len(s))
    b = (float(np.mean(l)), float(np.std(l, ddof=1)), len(l))
    return (f"Validation macro PR-AUC {txt(a, 4)} (out of fold) vs {txt(b, 4)} for LightGBM alone, so validation "
            f"does not favour the stack" if a[0] <= b[0] else
            f"Validation macro PR-AUC {txt(a, 4)} (out of fold) vs {txt(b, 4)} for LightGBM alone")


def status_rows() -> list:
    """[item, status, what was run, key number, wording] for the nine items."""
    out = []
    # 1 multi cell line
    tr = {m: stat("E6_a549_transfer", m, "macro", "roc_auc") for m in A549_MODELS}
    ref = {m: stat("E6_a549_ref", m, "macro", "roc_auc") for m in A549_MODELS}
    ntr, nref = sum(v[2] for v in tr.values() if v), sum(v[2] for v in ref.values() if v)
    st = "Done" if ntr >= 9 and nref >= 9 else ("Partly" if ntr + nref else "Not done")
    seeds = ", ".join(f"{LABEL[m]} {ref[m][2] if ref[m] else 0}" for m in A549_MODELS)
    what = (f"A549 loaded and checked; Huh7 models scored on all A549 windows ({ntr}/9 runs); A549-trained "
            f"reference ({nref}/9 runs; seeds: {seeds})")
    key, words = "n/a", ""
    have = [m for m in A549_MODELS if tr[m]]
    if have:
        best = max(have, key=lambda m: tr[m][0])
        key = f"Huh7→A549 macro ROC-AUC, best {LABEL[best]}: {txt(tr[best])}"
        words = f"on Huh7 itself the same model reaches {txt(stat(HUH7[best], best, 'macro', 'roc_auc'))}"
        same = stat("E6_a549_transfer", best, "macro", "roc_auc", "test_a549_test_units")
        if ref[best]:
            key += f"; same A549 test units: transfer {txt(same)} vs trained on A549 {txt(ref[best])}"
            words += "; on the same test units the transferred model is " + versus(same, ref[best], "transfer",
                                                                                 "A549 training")
    out.append(["Multi-cell-line validation (A549)", st, what, key, words])
    # 2 fusion
    a = stat("E6_fusion", "stacked_fusion", "macro", "roc_auc")
    l = stat("E5_improve", "improved_lgbm", "macro", "roc_auc")
    e = stat("E5_improve", "improved_ensemble", "macro", "roc_auc")
    out.append(["Adaptive (learned) fusion", _status(a[2] if a else 0, 3),
                "Per-marker logistic regression on improved LightGBM + SSL-GRU scores, fitted on validation",
                f"test macro ROC-AUC {txt(a)}, lift {txt(stat('E6_fusion', 'stacked_fusion', 'macro', 'lift'), 2)}",
                f"ROC-AUC: {versus(a, l, 'stacked', 'LightGBM alone')}; {versus(a, e, 'stacked', 'rank average')}. Lift: "
                f"{versus(stat('E6_fusion', 'stacked_fusion', 'macro', 'lift'), stat('E5_improve', 'improved_lgbm', 'macro', 'lift'), 'stacked', 'LightGBM alone', 2)}. "
                f"{fusion_validation()}"])
    # 3 edge
    t = Path("results/E6_edge/edge_table.csv")
    if t.exists():
        d = pd.read_csv(t).set_index("model")
        q, f = d.loc["SSL-GRU INT8 (dynamic)"], d.loc["SSL-GRU float32"]
        o = d.loc["SSL-GRU float32 ONNX"]
        change = float(q.roc_auc_change_vs_ssl_gru_fp32)
        key = (f"INT8 vs float32: {q.size_kb:.1f} vs {f.size_kb:.1f} KB; 1 window {q.latency_1_window_ms_median:.2f} "
               f"vs {f.latency_1_window_ms_median:.2f} ms; test macro ROC-AUC change {change:+.3f}")

        def faster(a, b, col):
            r = b[col] / a[col]
            return f"{r:.1f}× faster" if r >= 1 else f"{1 / r:.1f}× slower"

        words = (f"INT8 is {f.size_kb / q.size_kb:.1f}× smaller, "
                 f"{faster(q, f, 'latency_1_window_ms_median')} on one window and "
                 f"{faster(q, f, 'latency_batch1024_ms_median')} on a batch of 1024, and "
                 f"{'loses' if change < 0 else 'gains'} ROC-AUC")
        v = Path("results/E6_edge/int8_validation.csv")
        if v.exists():
            c = pd.read_csv(v).query("quantised == 'GRU and linear head'").change
            words += f" (validation change {c.min():+.3f} to {c.max():+.3f} over 3 seeds)"
        words += (f". ONNX float32 keeps ROC-AUC and is {faster(o, f, 'latency_1_window_ms_median')} on one window, "
                  f"{faster(o, f, 'latency_batch1024_ms_median')} on a batch of 1024. Laptop CPU proxy; Raspberry Pi "
                  f"deployment not performed")
        out.append(["Edge-readiness benchmark", "Done",
                    "LightGBM, SSL-GRU float32, INT8 and ONNX; size and 1-thread latency (median of 200 runs)",
                    key, words])
    else:
        out.append(["Edge-readiness benchmark", "Not done",
                    "Code written (celia/edge.py); quantisation and ONNX export tried on an untrained GRU only", "n/a",
                    "no size, latency or accuracy numbers; laptop CPU proxy planned, Raspberry Pi deployment not performed"])
    # 4 SSM
    a = stat("E6_ssm", "selective_ssm", "macro", "roc_auc")
    b = stat("E2_gap0", "scratch_gru", "macro", "roc_auc")
    n = read("results/E6_ssm/selective_ssm/seed0/metrics.json")
    out.append(["Mamba-style selective state-space model", _status(a[2] if a else 0, 2),
                (f"{LABEL['selective_ssm']}, {n['n_params']:,} parameters, same protocol as the GRU; {a[2]} of 2 "
                 f"seeds finished (3 originally planned)" if n else
                 f"{LABEL['selective_ssm']}: code written, 1-epoch smoke run only"),
                f"test macro ROC-AUC {txt(a)}, lift {txt(stat('E6_ssm', 'selective_ssm', 'macro', 'lift'), 2)}" if a else "n/a",
                (versus(a, b, "SSM", "scratch GRU") + ("; single seed, so its own spread is unknown" if a[2] == 1 else ""))
                if a else "no result"])
    # 5 bio SSL
    sel = read("results/E6_biossl/val_selection.json")
    a = stat("E6_biossl", "bio_ssl_gru", "macro", "roc_auc")
    b = stat("E2_gap0", "ssl_gru", "macro", "roc_auc")
    if sel and a:
        v, o = sel["val"][sel["best"]], sel["val"]["ssl_next_frame (original)"]
        nv = {k: r["n_seeds"] for k, r in sel["val"].items() if k.startswith("bio")}
        va = (v["val_macro_pr_auc_mean"], v["val_macro_pr_auc_sd"], v["n_seeds"])
        vo = (o["val_macro_pr_auc_mean"], o["val_macro_pr_auc_sd"], o["n_seeds"])
        out.append(["Bio-informed self-supervised pretraining", "Done" if len(nv) == 3 and min(nv.values()) >= 3 else "Partly",
                    f"{len(nv)} pretraining variant(s) (seeds: " + ", ".join(f"{k} {n}" for k, n in nv.items()) +
                    f"); {sel['best']} chosen by the rule: {sel['rule']}",
                    f"val macro PR-AUC {txt(va, 4)} (original SSL {txt(vo, 4)}); test macro ROC-AUC {txt(a)}",
                    f"validation: {versus(va, vo, 'bio', 'next-frame SSL', 4)}; test: {versus(a, b, 'bio', 'next-frame SSL')}"])
    else:
        out.append(["Bio-informed self-supervised pretraining", "Not done",
                    "Code written (3 pretraining variants), 1-epoch smoke run only", "n/a", "no result"])
    # 6 ODE
    a = stat("E6_ode", "ode_rnn", "macro", "roc_auc")
    b = stat("E2_gap0", "scratch_gru", "macro", "roc_auc")
    n = read("results/E6_ode/ode_rnn/seed0/metrics.json")
    out.append(["Neural ODE", _status(a[2] if a else 0, 2),
                (f"{LABEL['ode_rnn']}, RK4 one step per frame, {n['n_params']:,} parameters, {a[2]} seed(s)" if n else
                 f"{LABEL['ode_rnn']}: code written, 1-epoch smoke run only"),
                f"test macro ROC-AUC {txt(a)}, lift {txt(stat('E6_ode', 'ode_rnn', 'macro', 'lift'), 2)}" if a else "n/a",
                versus(a, b, "ODE-RNN", "scratch GRU") if a else "no result"])
    # not attempted
    out.append(["Full end-to-end CELIA integration", "Not done", "Not attempted", "n/a",
                "future work: needs every component validated first"])
    out.append(["Physical Raspberry Pi deployment", "Not done", "Not attempted", "n/a",
                "future work: no hardware; the edge benchmark is a laptop-CPU proxy"])
    out.append(["Official Mamba-2", "Not done", "Not attempted", "n/a",
                "future work: needs CUDA kernels; the selective SSM above is a Mamba-style substitute"])
    stop = Path("results/E6_stop_reason.txt")
    if stop.exists():
        reason = stop.read_text(encoding="utf-8").strip()
        for r in out[:6]:
            if r[1] != "Done":
                r[4] = f"{r[4]}. {reason}"
    return out


def future_work_section(add) -> None:
    rows = status_rows()
    if all(r[1] == "Not done" for r in rows):
        return
    add("## 3c. Future work from the previous evaluation: status\n")
    add("Split `split_v1` (A549: its own unit split made the same way), clean labels, censored windows, gap 0. "
        "Choices were made on validation macro PR-AUC only; each final model was scored on test once. "
        "\"Comparable\" means the difference is within the larger seed SD; no significance is claimed.\n")
    add(md_table(["#", "Item", "Status", "What was run", "Key number", "Result in words"],
                 [[i + 1] + r for i, r in enumerate(rows)]))
    add("")
    t = a549_table()
    if len(t):
        add("**Cross-cell-line results (macro-average and per marker)**\n")
        for metric, ttl in [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("lift", "PR-AUC lift")]:
            add(f"*{ttl}*\n")
            add(md_table(["Model", "Train → test", "Lyso", "TMRM", "ROS", "Macro-avg"],
                         [[r["model"], r["setting"]] + [r[f"{metric}_{s}"] for s in SCOPES] for _, r in t.iterrows()]))
            add("")
    chk = read("results/E6_a549_transfer/data_check.json")
    if chk:
        add("**A549 data (markers shared with Huh7: Lyso, TMRM, ROS; clean label policy)**\n")
        add(md_table(["Marker", "Cells", "Event", "No event (+Inf)", "−Inf", "NaN", "Kept", "Median event time (h): A549 / Huh7"],
                     [[NAME[m], c["trajectories_all"], c["events"], c["no_event_posinf"], c["excluded_neginf"],
                       c["excluded_nan"], c["clean_trajectories"],
                       f"{c['event_hours_median']:.1f} / {chk['counts_Huh7'][m]['event_hours_median']:.1f}"]
                      for m, c in ((m, chk["counts_A549"][m]) for m in MARKERS)]))
        w = chk["windows_clean_gap0"]
        frames = ", ".join(f"{k}: {v}" for k, v in sorted(chk["frames_per_recording"].items()))
        add(f"\n- Same file layout, 7-column STATE files and 10-minute sampling; event frame = hours × 6 − 1. Unlike "
            f"Huh7, recordings differ in length (frames: number of files — {frames}), which the loader now allows.")
        rates = {n: stat(e, "improved_lgbm", "tmrm", "pos_rate", "test") for n, e in
                 [("Huh7", HUH7["improved_lgbm"]), ("A549", "E6_a549_ref")]}
        if all(rates.values()):
            add(f"- Positive rates differ between the test sets (TMRM: Huh7 {100 * rates['Huh7'][0]:.1f}%, A549 "
                f"{100 * rates['A549'][0]:.1f}%), so PR-AUC and lift are comparable only between rows scored on the "
                f"same windows; ROC-AUC is less affected.")
        add(f"- {chk['units']:,} experimental units; {w['total']:,} windows, {w['positives']:,} positives. Other "
            f"markers present only in A549 ({', '.join(x for x in chk['markers_all_a549'] if x not in MARKERS)}) "
            f"were not used.")
        add("- Event-time convention: aligned on the fitted event time, the median trace turns down at time 0 in both "
            "cell lines for all three markers (`figures/a549_event_alignment.png`).")
        add("- Median raw intensity A549 / Huh7: " + ", ".join(
            f"{NAME[m]} {chk['median_level']['A549'][m]:.1f} / {chk['median_level']['Huh7'][m]:.1f}" for m in MARKERS) + ".")
        if "split" in chk:
            add("- A549 split (`splits/a549_split_v1.json`): " + "; ".join(
                f"{k} {v['units']} units, {v['windows']:,} windows, {v['positives']:,} positives"
                for k, v in chk["split"].items()) + ".")
        add("")
    eps = [read(f) for f in sorted(Path("results/E6_a549_ref").glob("*_gru/seed*/metrics.json"))]
    if eps:
        add(f"- A549-trained GRUs, same 20-epoch cap as on Huh7: best epochs {', '.join(str(d['best_epoch']) for d in eps)}; "
            f"runs at or near the cap may still have been improving.")
        add("")
    rc = Path("results/E6_a549_transfer/huh7_retrain_check.csv")
    if rc.exists():
        r = pd.read_csv(rc)
        g = r.groupby("variant").difference.apply(lambda s: s.abs().max())
        add("- The Huh7 weights were not stored in the earlier runs, so the three transfer models were retrained with "
            "the same code and seeds (two CPU threads instead of four for the GRUs). Largest absolute change in "
            "validation macro PR-AUC against the original runs: " +
            ", ".join(f"{k} {v:.4f}" for k, v in g.items()) + ".\n")
    e = Path("results/E6_edge/edge_table.csv")
    if e.exists():
        d = pd.read_csv(e).fillna("")
        add("**Edge-readiness table — laptop CPU proxy; Raspberry Pi deployment not performed** (1 thread, median of "
            "200 runs, from raw window to score)\n")
        add(md_table(["Model", "Size (KB)", "1 window (ms), median / p95", "Batch of 1024 (ms), median / p95",
                      "Test macro ROC-AUC (3 seeds)", "Change vs float32"],
                     [[r.model, r.size_kb,
                       f"{r.latency_1_window_ms_median:.3f} / {r.latency_1_window_ms_p95:.3f}",
                       f"{r.latency_batch1024_ms_median:.1f} / {r.latency_batch1024_ms_p95:.1f}",
                       f"{r.test_macro_roc_auc_mean:.4f} ± {r.test_macro_roc_auc_sd:.4f}",
                       f"{round(float(r.roc_auc_change_vs_ssl_gru_fp32), 4) + 0.0:+.4f}"
                       if r.roc_auc_change_vs_ssl_gru_fp32 != "" else "–"]
                      for r in d.itertuples()]))
        add("\nSize and latency use the seed-0 models. LightGBM latency includes feature computation, GRU latency "
            "includes input normalisation. Other applications were open on the laptop during timing, so the 95th "
            "percentiles are well above some medians.")
        v = Path("results/E6_edge/int8_validation.csv")
        if v.exists():
            c = pd.read_csv(v)
            g = c.groupby("quantised").change.mean()
            add(f"- Cross-check on validation windows (`int8_validation.csv`, engine `{c.engine.iat[0]}`): mean change "
                f"in macro ROC-AUC " + ", ".join(f"{k} {round(x, 4) + 0.0:+.4f}" for k, x in g.items()) + ".")
        add("")
    sel = read("results/E6_biossl/val_selection.json")
    if sel:
        add("**Bio-informed pretraining, validation (selection)**\n")
        add(md_table(["Pretraining", "Seeds", "Val macro PR-AUC", "Val macro ROC-AUC"],
                     [[k, v["n_seeds"], f"{v['val_macro_pr_auc_mean']:.4f} ± {v['val_macro_pr_auc_sd']:.4f}",
                       f"{v['val_macro_roc_auc_mean']:.4f} ± {v['val_macro_roc_auc_sd']:.4f}"]
                      for k, v in sel["val"].items()]))
        add("\nObjectives: `multi` = predict the next 3 frames; `sign` = auxiliary sign of the 30-minute level slope "
            "computed from the trace (never from event labels); `full` adds random intensity scaling ×[0.8, 1.2] and "
            "a baseline shift.\n")
    note = Path("results/E6_notes.md")
    if note.exists():
        add(note.read_text(encoding="utf-8").strip())
        add("")


def main():
    retrain_check()
    a549_table()
    fig_a549()
    fig_all()


if __name__ == "__main__":
    main()
