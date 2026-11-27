"""Write results/SUMMARY.md (slide-ready summary) from the data and the results.

    python scripts/make_summary.py

All numbers are computed here from the cached data and results/*/metrics.json. Two hand-written inputs are
read if present: results/takeaways.md (the takeaway bullets) and results/run_status.txt (a note about runs that
were stopped early).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import e6_report  # noqa: E402
import report  # noqa: E402
from celia.models import GRUClassifier, count_params  # noqa: E402
from celia.splits import load_split, split_table  # noqa: E402
from celia.windows import get_trajectories, make_windows  # noqa: E402

MARKERS = ["lyso", "tmrm", "ros"]
NAME = report.MARKER_NAME
LABEL = report.LABEL
MODELS = report.MODEL_ORDER[:5]          # original models; the improved ones have their own section
IMPROVED = report.MODEL_ORDER[5:8]


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def ms(mean, sd, n, dec=3):
    if pd.isna(mean):
        return "n/a"
    return f"{mean:.{dec}f} ± {0 if pd.isna(sd) else sd:.{dec}f}" if n > 1 else f"{mean:.{dec}f}"


def get(agg, exp, model, scope, metric):
    r = agg[(agg.experiment == exp) & (agg.model == model) & (agg.scope == scope)]
    if r.empty:
        return None
    r = r.iloc[0]
    return r[f"{metric}_mean"], r[f"{metric}_sd"], int(r.n_seeds)


def cell(agg, exp, model, scope, metric, dec=3):
    g = get(agg, exp, model, scope, metric)
    return "n/a" if g is None else ms(*g[:2], g[2], dec)


def positives_by_convention(meta, hist=20, horizon=3):
    t = np.arange(hist - 1, 180 - horizon)
    e = meta.event_frame.to_numpy()
    e = e[np.isfinite(e)]

    def pos(ev):
        return int(((t[None, :] < ev[:, None]) & (ev[:, None] <= t[None, :] + horizon)).sum())

    return pos(e), pos(e + 1)


def count_windows(meta, hist=20, horizon=3, gap=0, censor=False):
    """(windows, positives) from the event frames alone, same rules as celia.windows (no arrays built)."""
    t = np.arange(hist - 1, 180 - gap - horizon)[None, :]
    e = meta.event_frame.to_numpy()[:, None]
    with np.errstate(invalid="ignore"):
        pos = (t + gap < e) & (e <= t + gap + horizon)
        keep = np.ones(pos.shape, dtype=bool)
        if censor:
            keep &= ~(e <= t)
        if gap > 0:
            keep &= ~((t < e) & (e <= t + gap))
    return int(keep.sum()), int((pos & keep).sum())


def verdict(a, b, name_a, name_b):
    """Compare two (mean, sd, n); 'comparable' when the gap is within the larger seed SD."""
    if a is None or b is None:
        return "n/a"
    d = a[0] - b[0]
    thr = max(0 if pd.isna(a[1]) else a[1], 0 if pd.isna(b[1]) else b[1])
    if abs(d) <= thr:
        return f"comparable (Δ {d:+.3f} within seed SD {thr:.3f})"
    return f"{name_a if d > 0 else name_b} higher (Δ {d:+.3f} vs seed SD {thr:.3f})"


def improvements_section(add, agg):
    import json
    d = Path("results/E5_improve")
    if not (d / "selection.json").exists():
        return
    sel = json.loads((d / "selection.json").read_text())
    vs = pd.read_csv(d / "val_selection.csv").fillna("")
    add("## 3b. Improvements (selected on validation)\n")
    add("Variants tried at gap 0 (clean labels, censored, same fixed split): a per-window z-score of the level "
        "channel (the difference channel is divided by the same window std; dividing by the first frames' mean is "
        "unsafe because 8–25% of windows have a non-positive baseline after background subtraction), the marker "
        "(one-hot) as an extra input (concatenated to the GRU's last hidden state, or as a categorical LightGBM "
        "feature), richer LightGBM features (17 per level channel on the raw and the z-scored level), and a rank-average "
        "ensemble. Every choice used the validation macro PR-AUC (mean of Lyso, TMRM, ROS); test metrics were computed "
        "only for the chosen variants, once, from stored scores.\n")
    add("**Validation selection (mean ± SD over seeds):**\n")
    add(md_table(["Variant", "Kind", "Seeds", "Val macro PR-AUC", "Val macro ROC-AUC", "Chosen"],
                 [[r.variant, r.kind, r.n_seeds, r.val_macro_pr_auc, r.val_macro_roc_auc, r.selected]
                  for r in vs.itertuples()]))
    add(f"\nChosen on validation: neural **{sel['gru']}**, LightGBM **{sel['lgbm']}**, and their ensemble.\n")
    exps = [("E5_improve", "0"), ("E5_improve_gap3", "30"), ("E5_improve_gap6", "60")]
    for metric, ttl, dec in [("roc_auc", "ROC-AUC", 3), ("lift", "PR-AUC lift", 2), ("pr_auc", "PR-AUC", 3),
                             ("bss", "Brier skill score", 3)]:
        add(f"**Test, gap 0 — {ttl}** (original baselines vs chosen variants)\n")
        rows = []
        for m in ["lightgbm", "scratch_gru", "ssl_gru"] + IMPROVED:
            e = "E2_gap0" if m in MODELS else "E5_improve"
            rows.append([LABEL[m]] + [cell(agg, e, m, s, metric, dec) for s in MARKERS + ["macro"]])
        add(md_table(["Model", "Lyso", "TMRM", "ROS", "Macro-avg"], rows))
        add("")
    add("**Chosen variants versus the original baselines, gap 0, macro-average** "
        "(\"comparable\" = difference within the larger seed SD; no significance claimed)\n")
    rows = []
    for m in IMPROVED:
        for base in ["lightgbm", "scratch_gru", "ssl_gru"]:
            for metric, nm in [("roc_auc", "ROC-AUC"), ("lift", "Lift")]:
                rows.append([LABEL[m], LABEL[base], nm,
                             verdict(get(agg, "E5_improve", m, "macro", metric),
                                     get(agg, "E2_gap0", base, "macro", metric), LABEL[m], LABEL[base])])
    add(md_table(["Improved", "vs original", "Metric", "Result"], rows))
    add("")
    have = [(e, g) for e, g in exps[1:] if not agg[agg.experiment == e].empty]
    if have:
        add("**Improved models at larger gaps (macro-average, test)**\n")
        for metric, ttl, dec in [("roc_auc", "ROC-AUC", 3), ("lift", "PR-AUC lift", 2)]:
            rows = []
            for m in IMPROVED:
                rows.append([LABEL[m]] + [cell(agg, e, m, "macro", metric, dec) for e, _ in [exps[0]] + have])
            for m in ["lightgbm", "scratch_gru", "ssl_gru"]:
                rows.append([LABEL[m] + " (original)"] + [cell(agg, f"E2_gap{g}", m, "macro", metric, dec)
                                                          for g in [0] + [int(x) // 10 for _, x in have]])
            add(f"*{ttl}*\n")
            add(md_table(["Model"] + [f"gap {g} min" for _, g in [exps[0]] + have], rows))
            add("")
    note = d / "notes.md"
    if note.exists():
        add(note.read_text(encoding="utf-8").strip())
        add("")


def main():
    rd = Path("results")
    df = report.collect()
    agg = report.aggregate(df)
    meta = get_trajectories("old").meta
    split = load_split()
    w_main = make_windows(20, 3, 0, True, "clean")
    n_all, pos_all = count_windows(meta, censor=False)
    n_oc, _ = count_windows(meta, censor=True)
    L = []
    add = L.append

    add("# CELIA: results summary\n")
    add("Predicting whether an annotated single-cell event (LMP / MOMP / oxidative burst) occurs in the next "
        "30 minutes from the preceding 200 minutes of a fluorescence trace. Huh7 cells, Zenodo 1418377.\n")
    status = Path("results/run_status.txt")
    if status.exists():
        add(f"> **Run status:** {status.read_text().strip()}\n")

    # ---------------- dataset
    add("## 1. Dataset and labels\n")
    cnt = meta.groupby(["marker", "event_status"]).size().unstack(fill_value=0)
    rows = []
    for m in MARKERS:
        c = cnt.loc[m]
        kept = c.get("event", 0) + c.get("pos_inf", 0)
        rows.append([NAME[m], int(c.sum()), int(c.get("event", 0)), int(c.get("pos_inf", 0)),
                     int(c.get("neg_inf", 0)), int(c.get("nan", 0)), int(kept),
                     f"{100 * c.get('event', 0) / kept:.0f}%"])
    tot = cnt.sum()
    kept = tot.get("event", 0) + tot.get("pos_inf", 0)
    rows.append(["**All**", int(tot.sum()), int(tot.get("event", 0)), int(tot.get("pos_inf", 0)),
                 int(tot.get("neg_inf", 0)), int(tot.get("nan", 0)), int(kept),
                 f"{100 * tot.get('event', 0) / kept:.0f}%"])
    add(md_table(["Marker", "Cells", "Event (finite)", "No event (+Inf)", "−Inf", "NaN", "Kept (clean)",
                  "Events / kept"], rows))
    add("\n- **Label policy (default `clean`)**: finite fitted event time = event; `+Inf` (no breakdown inside the "
        "30 h recording) = no event; `-Inf` and `NaN` (fit has no rising part / detection failed) cells are "
        "excluded. The `old` policy treats every non-finite value as no event.")
    add("- **Windows**: 20 frames × [level, first difference], label = event in the next 3 frames (30 min), "
        "windows after the event are dropped (censoring). Normalisation from the training split only.")
    add(f"- **Units**: {meta.unit_id.nunique()} experimental units (date × condition × measurement), "
        f"{len(meta):,} traces, 180 frames at 10 min.\n")
    st = split_table(w_main, split)
    rows = []
    for s in ["train", "val", "test"]:
        a = st[(st.split == s) & (st.group == "all")].iloc[0]
        row = [s, int(a.units), int(a.cells), f"{int(a.windows):,}", f"{int(a.positives):,}",
               f"{100 * a.pos_rate:.2f}%"]
        for m in MARKERS:
            b = st[(st.split == s) & (st.group == m)].iloc[0]
            row.append(f"{int(b.positives):,} ({100 * b.pos_rate:.2f}%)")
        rows.append(row)
    add("**Split (fixed, by unit; stratified by condition × date; clean labels, gap 0):**\n")
    add(md_table(["Split", "Units", "Cells", "Windows", "Positives", "Pos. rate", "Lyso pos. (rate)",
                  "TMRM pos. (rate)", "ROS pos. (rate)"], rows))
    add("")

    # ---------------- audit
    p_ok, p_old = positives_by_convention(meta)
    n_excl = int(tot.get("neg_inf", 0) + tot.get("nan", 0))
    add("## 2. Audit findings (what changed versus the lost pipeline)\n")
    add(f"1. **One-frame label offset.** The old code compared the 1-based event frame (hours × 6) with 0-based "
        f"window ends, so events were labelled up to one frame in the past. Correct 0-based convention "
        f"(hours × 6 − 1): **{p_ok:,}** positive windows instead of **{p_old:,}** "
        f"({p_old - p_ok:,} spurious positives, {100 * (p_old - p_ok) / p_old:.1f}%).")
    add(f"2. **Non-finite event times are not all \"no event\".** {n_excl:,} of {len(meta):,} cells "
        f"({100 * n_excl / len(meta):.0f}%) have `-Inf` ({int(tot.get('neg_inf', 0)):,}) or `NaN` "
        f"({int(tot.get('nan', 0)):,}) event times. From the authors' fitting code these mean \"no rising part\" "
        f"and \"detection failed\", not \"no event\". They are excluded under the clean policy; only "
        f"`+Inf` ({int(tot.get('pos_inf', 0)):,} cells) is a genuine no-event label.")
    n_main = len(w_main)
    add(f"3. **Post-event windows are not negatives.** Windows after the event were counted as negatives. "
        f"Censoring removes them: {n_all:,} windows → {n_oc:,} (old labels, censored) → **{n_main:,}** "
        f"(clean labels, censored), a {100 * (1 - n_main / n_all):.0f}% reduction with all "
        f"{int(w_main.y.sum()):,} positives kept. Positive rate: {100 * pos_all / n_all:.2f}% → "
        f"{100 * w_main.y.mean():.2f}%.")
    n_par = count_params(GRUClassifier(2, 64))
    add(f"4. **Parameter count.** The GRU (hidden 64, 1 layer, input 2, linear head) has **{n_par:,}** trainable "
        f"parameters (counted from the model), not 1,793.")
    pr = get(agg, "E2_gap0", "marker_prior", "pooled", "roc_auc")
    pr_m = get(agg, "E2_gap0", "marker_prior", "macro", "roc_auc")
    add(f"5. **Pooled ROC-AUC mostly reflects the marker mix.** A \"model\" that only knows the marker "
        f"(score = marker's training positive rate) reaches pooled ROC-AUC **{pr[0]:.3f}**, but "
        f"{pr_m[0]:.3f} within each marker. Per-marker and macro-averaged numbers are the main results; "
        f"pooled numbers are reported with this reference row.\n")
    rows = []
    for m in MODELS:
        rows.append([LABEL[m], cell(agg, "E2_gap0", m, "pooled", "roc_auc"), cell(agg, "E2_gap0", m, "macro", "roc_auc")])
    add(md_table(["Model (gap 0)", "Pooled ROC-AUC", "Macro-avg ROC-AUC"], rows))
    add("")

    # ---------------- results
    add("## 3. Results\n")
    add("Test split, mean ± SD over seeds. Lift = PR-AUC / that marker's own test positive rate; BSS = Brier skill "
        "score of the val-Platt-calibrated probabilities against a constant predictor equal to that marker's own "
        "test base rate. The slope rule and marker prior are deterministic (SD 0). Seeds per model: "
        + ", ".join(f"{LABEL[m]} {get(agg, 'E2_gap0', m, 'macro', 'roc_auc')[2]}" for m in MODELS
                    if get(agg, 'E2_gap0', m, 'macro', 'roc_auc')) + ".\n")
    for metric, ttl, dec in [("roc_auc", "ROC-AUC", 3), ("lift", "PR-AUC lift", 2), ("pr_auc", "PR-AUC", 3),
                             ("bss", "Brier skill score", 3)]:
        add(f"**Gap 0 — {ttl}**\n")
        rows = [[LABEL[m]] + [cell(agg, "E2_gap0", m, s, metric, dec) for s in MARKERS + ["macro"]] for m in MODELS]
        add(md_table(["Model", "Lyso", "TMRM", "ROS", "Macro-avg"], rows))
        add("")
    add("**Does SSL pretraining help? SSL-GRU vs scratch GRU and vs LightGBM, gap 0** "
        "(\"comparable\" = difference within the larger of the two seed SDs; 3 seeds, no significance claimed)\n")
    rows = []
    for s in MARKERS + ["macro"]:
        for metric, nm in [("roc_auc", "ROC-AUC"), ("lift", "Lift")]:
            a = get(agg, "E2_gap0", "ssl_gru", s, metric)
            b = get(agg, "E2_gap0", "scratch_gru", s, metric)
            c = get(agg, "E2_gap0", "lightgbm", s, metric)
            rows.append([NAME[s], nm, verdict(a, b, "SSL-GRU", "scratch"), verdict(a, c, "SSL-GRU", "LightGBM")])
    add(md_table(["Scope", "Metric", "SSL-GRU vs scratch GRU", "SSL-GRU vs LightGBM"], rows))
    add("")

    gaps = [("E2_gap0", "0"), ("E2_gap3", "30"), ("E2_gap6", "60")]
    present = [g for g in gaps if not agg[agg.experiment == g[0]].empty]
    add("**Effect of the gap (macro-average over Lyso, TMRM, ROS)**\n")
    for metric, ttl, dec in [("roc_auc", "ROC-AUC", 3), ("lift", "PR-AUC lift", 2)]:
        rows = []
        for m in MODELS:
            vals = [cell(agg, e, m, "macro", metric, dec) for e, _ in present]
            first, last = (get(agg, present[0][0], m, "macro", metric), get(agg, present[-1][0], m, "macro", metric))
            ch = "n/a" if first is None or last is None or first[0] == 0 else f"{100 * (last[0] / first[0] - 1):+.0f}%"
            rows.append([LABEL[m]] + vals + [ch])
        add(f"*{ttl}*\n")
        add(md_table(["Model"] + [f"gap {g} min" for _, g in present] + [f"change {present[0][1]}→{present[-1][1]} min"],
                     rows))
        add("")
    sens = agg[agg.experiment == "sens_old_gap0"]
    if not sens.empty:
        add("**Sensitivity: old label policy (every non-finite = no event, nothing excluded), gap 0, censored**\n")
        rows = []
        for m in ["scratch_gru", "ssl_gru"]:
            for s in MARKERS + ["macro"]:
                a = get(agg, "sens_old_gap0", m, s, "roc_auc")
                b = get(agg, "E2_gap0", m, s, "roc_auc")
                if a is None:
                    continue
                rows.append([LABEL[m], NAME[s], ms(*a[:2], a[2]), ms(*b[:2], b[2]), a[2]])
        add(md_table(["Model", "Scope", "ROC-AUC, old labels", "ROC-AUC, clean labels", "Seeds (old)"], rows))
        add("")


    improvements_section(add, agg)
    e6_report.retrain_check()
    e6_report.future_work_section(add)
    # ---------------- takeaways
    add("## 4. Takeaways\n")
    tk = Path("results/takeaways.md")
    add(tk.read_text().strip() if tk.exists() else "_(takeaways are written once all runs are finished)_")
    add("")

    add("## 5. Limitations\n")
    if (Path("results") / "E6_a549_transfer" / "improved_lgbm").exists():
        add("- Model development used Huh7 only; A549 serves as a second cell line from the same study and lab, so "
            "it is not an independent external validation.")
    else:
        add("- One cell line (Huh7); A549 is available but not used.")
    add("- Event labels come from curve fits (a threshold-based breakdown time), not from manual annotation; "
        "`-Inf`/`NaN` cells (30%) are excluded, so the evaluation covers cells with a clean fit. The TMRM fit "
        "semantics could not be fully reproduced from the published code.")
    add(f"- Few ROS events: {int(cnt.loc['ros'].get('event', 0))} events in {int(cnt.loc['ros'].sum()):,} cells, "
        f"{int(st[(st.split == 'test') & (st.group == 'ros')].positives.iloc[0])} positive test windows.")
    add("- Roughly 54 test units; neighbouring windows of one cell are strongly correlated, so the effective "
        "sample size is far below the window count.")
    add("- CPU-only runs on a laptop; 3 seeds per configuration, so seed SDs are themselves noisy.")
    add("- Normalisation is global per channel (arbitrary fluorescence units differ a lot between cells).\n")
    add("## 6. Next steps\n")
    add("- More seeds (5 or more) and confidence intervals over test units.")
    if not (Path("results") / "E6_a549_transfer" / "improved_lgbm").exists():
        add("- Cross-cell-line test on A549 (train on Huh7, evaluate on A549 without retraining).")
    else:
        add("- Domain adaptation or per-recording calibration for the Huh7 → A549 transfer; data from another lab.")
    add("- End-to-end CELIA integration (after each component is validated), deployment on a physical Raspberry Pi, "
        "and the official Mamba-2 on a CUDA machine.")
    add("- TS2Vec-style contrastive pretraining as a stronger self-supervised baseline than next-frame prediction.")
    add("- Longer gaps (12 frames = 120 min), LSTM and equal-epoch scratch controls, per-unit bootstrap.")
    add("- Write up as a 4-page EMBC 2027 submission.\n")
    add("## 7. Files\n")
    add("- `results/per_marker_table.csv` (main table), `results/pooled_table.csv`, `*_numeric.csv` (separate mean/SD), "
        "`results/<experiment>/<model>/seed<N>/metrics.json` (per run).")
    add("- `figures/per_marker_bars.png`, `gap_sweep.png`, `gap_sweep_per_marker.png`, `label_check.png`, "
        "`pipeline_diagram.png`, `dataset_stats.png`.")
    add("- `splits/split_v1.json` (fixed unit split); `splits/a549_split_v1.json` (A549 units).")
    add("- Future-work round: `results/E6_*/`, `results/E6_a549_transfer/a549_table.csv`, `figures/a549_transfer.png`, "
        "`figures/future_work_results.png`, `figures/a549_event_alignment.png`.")
    Path("results/SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote results/SUMMARY.md")


if __name__ == "__main__":
    main()
