# CELIA: results summary

Predicting whether an annotated single-cell event (LMP / MOMP / oxidative burst) occurs in the next 30 minutes from the preceding 200 minutes of a fluorescence trace. Huh7 cells, Zenodo 1418377.

## 1. Dataset and labels

| Marker | Cells | Event (finite) | No event (+Inf) | −Inf | NaN | Kept (clean) | Events / kept |
|---|---|---|---|---|---|---|---|
| Lyso | 3787 | 2785 | 95 | 779 | 128 | 2880 | 97% |
| TMRM | 2601 | 979 | 527 | 396 | 699 | 1506 | 65% |
| ROS | 2538 | 417 | 1418 | 422 | 281 | 1835 | 23% |
| **All** | 8926 | 4181 | 2040 | 1597 | 1108 | 6221 | 67% |

- **Label policy (default `clean`)**: finite fitted event time = event; `+Inf` (no breakdown inside the 30 h recording) = no event; `-Inf` and `NaN` (fit has no rising part / detection failed) cells are excluded. The `old` policy treats every non-finite value as no event.
- **Windows**: 20 frames × [level, first difference], label = event in the next 3 frames (30 min), windows after the event are dropped (censoring). Normalisation from the training split only.
- **Units**: 270 experimental units (date × condition × measurement), 8,926 traces, 180 frames at 10 min.

**Split (fixed, by unit; stratified by condition × date; clean labels, gap 0):**

| Split | Units | Cells | Windows | Positives | Pos. rate | Lyso pos. (rate) | TMRM pos. (rate) | ROS pos. (rate) |
|---|---|---|---|---|---|---|---|---|
| train | 173 | 4002 | 325,229 | 7,253 | 2.23% | 4,762 (6.98%) | 1,731 (1.90%) | 760 (0.46%) |
| val | 43 | 1018 | 80,815 | 1,752 | 2.17% | 1,155 (8.23%) | 396 (1.60%) | 201 (0.48%) |
| test | 54 | 1201 | 97,541 | 2,042 | 2.09% | 1,375 (7.48%) | 436 (1.57%) | 231 (0.45%) |

## 2. Audit findings (what changed versus the lost pipeline)

1. **One-frame label offset.** The old code compared the 1-based event frame (hours × 6) with 0-based window ends, so events were labelled up to one frame in the past. Correct 0-based convention (hours × 6 − 1): **11,047** positive windows instead of **11,178** (131 spurious positives, 1.2%).
2. **Non-finite event times are not all "no event".** 2,705 of 8,926 cells (30%) have `-Inf` (1,597) or `NaN` (1,108) event times. From the authors' fitting code these mean "no rising part" and "detection failed", not "no event". They are excluded under the clean policy; only `+Inf` (2,040 cells) is a genuine no-event label.
3. **Post-event windows are not negatives.** Windows after the event were counted as negatives. Censoring removes them: 1,410,308 windows → 930,975 (old labels, censored) → **503,585** (clean labels, censored), a 64% reduction with all 11,047 positives kept. Positive rate: 0.78% → 2.19%.
4. **Parameter count.** The GRU (hidden 64, 1 layer, input 2, linear head) has **13,121** trainable parameters (counted from the model), not 1,793.
5. **Pooled ROC-AUC mostly reflects the marker mix.** A "model" that only knows the marker (score = marker's training positive rate) reaches pooled ROC-AUC **0.789**, but 0.500 within each marker. Per-marker and macro-averaged numbers are the main results; pooled numbers are reported with this reference row.

| Model (gap 0) | Pooled ROC-AUC | Macro-avg ROC-AUC |
|---|---|---|
| Marker prior | 0.789 ± 0.000 | 0.500 ± 0.000 |
| Slope rule | 0.714 ± 0.000 | 0.675 ± 0.000 |
| LightGBM | 0.870 ± 0.000 | 0.784 ± 0.001 |
| Scratch GRU | 0.863 ± 0.010 | 0.766 ± 0.019 |
| SSL-GRU | 0.861 ± 0.007 | 0.766 ± 0.012 |

## 3. Results

Test split, mean ± SD over seeds. Lift = PR-AUC / that marker's own test positive rate; BSS = Brier skill score of the val-Platt-calibrated probabilities against a constant predictor equal to that marker's own test base rate. The slope rule and marker prior are deterministic (SD 0). Seeds per model: Marker prior 3, Slope rule 3, LightGBM 3, Scratch GRU 3, SSL-GRU 3.

**Gap 0 — ROC-AUC**

| Model | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|
| Marker prior | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| Slope rule | 0.699 ± 0.000 | 0.613 ± 0.000 | 0.714 ± 0.000 | 0.675 ± 0.000 |
| LightGBM | 0.754 ± 0.000 | 0.776 ± 0.002 | 0.820 ± 0.002 | 0.784 ± 0.001 |
| Scratch GRU | 0.766 ± 0.005 | 0.749 ± 0.027 | 0.782 ± 0.026 | 0.766 ± 0.019 |
| SSL-GRU | 0.769 ± 0.006 | 0.742 ± 0.024 | 0.787 ± 0.016 | 0.766 ± 0.012 |

**Gap 0 — PR-AUC lift**

| Model | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|
| Marker prior | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Slope rule | 2.00 ± 0.00 | 2.58 ± 0.00 | 2.33 ± 0.00 | 2.30 ± 0.00 |
| LightGBM | 2.41 ± 0.03 | 5.57 ± 0.15 | 4.02 ± 0.12 | 4.00 ± 0.08 |
| Scratch GRU | 2.44 ± 0.06 | 4.84 ± 0.55 | 3.09 ± 0.42 | 3.46 ± 0.34 |
| SSL-GRU | 2.48 ± 0.09 | 5.34 ± 0.90 | 3.28 ± 0.67 | 3.70 ± 0.49 |

**Gap 0 — PR-AUC**

| Model | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|
| Marker prior | 0.075 ± 0.000 | 0.016 ± 0.000 | 0.004 ± 0.000 | 0.032 ± 0.000 |
| Slope rule | 0.150 ± 0.000 | 0.041 ± 0.000 | 0.010 ± 0.000 | 0.067 ± 0.000 |
| LightGBM | 0.180 ± 0.002 | 0.088 ± 0.002 | 0.018 ± 0.001 | 0.095 ± 0.001 |
| Scratch GRU | 0.183 ± 0.005 | 0.076 ± 0.009 | 0.014 ± 0.002 | 0.091 ± 0.005 |
| SSL-GRU | 0.186 ± 0.007 | 0.084 ± 0.014 | 0.015 ± 0.003 | 0.095 ± 0.005 |

**Gap 0 — Brier skill score**

| Model | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|
| Marker prior | -0.001 ± 0.000 | -0.001 ± 0.000 | -0.001 ± 0.000 | -0.001 ± 0.000 |
| Slope rule | -0.025 ± 0.000 | 0.001 ± 0.000 | -0.047 ± 0.000 | -0.023 ± 0.000 |
| LightGBM | 0.058 ± 0.000 | 0.031 ± 0.001 | -0.001 ± 0.000 | 0.029 ± 0.000 |
| Scratch GRU | 0.062 ± 0.003 | 0.025 ± 0.005 | -0.004 ± 0.004 | 0.028 ± 0.004 |
| SSL-GRU | 0.063 ± 0.005 | 0.027 ± 0.007 | -0.000 ± 0.002 | 0.030 ± 0.003 |

**Does SSL pretraining help? SSL-GRU vs scratch GRU and vs LightGBM, gap 0** ("comparable" = difference within the larger of the two seed SDs; 3 seeds, no significance claimed)

| Scope | Metric | SSL-GRU vs scratch GRU | SSL-GRU vs LightGBM |
|---|---|---|---|
| Lyso | ROC-AUC | comparable (Δ +0.003 within seed SD 0.006) | SSL-GRU higher (Δ +0.014 vs seed SD 0.006) |
| Lyso | Lift | comparable (Δ +0.041 within seed SD 0.092) | comparable (Δ +0.073 within seed SD 0.092) |
| TMRM | ROC-AUC | comparable (Δ -0.007 within seed SD 0.027) | LightGBM higher (Δ -0.034 vs seed SD 0.024) |
| TMRM | Lift | comparable (Δ +0.502 within seed SD 0.897) | comparable (Δ -0.228 within seed SD 0.897) |
| ROS | ROC-AUC | comparable (Δ +0.005 within seed SD 0.026) | LightGBM higher (Δ -0.033 vs seed SD 0.016) |
| ROS | Lift | comparable (Δ +0.192 within seed SD 0.668) | LightGBM higher (Δ -0.736 vs seed SD 0.668) |
| Macro-avg | ROC-AUC | comparable (Δ +0.000 within seed SD 0.019) | LightGBM higher (Δ -0.018 vs seed SD 0.012) |
| Macro-avg | Lift | comparable (Δ +0.245 within seed SD 0.492) | comparable (Δ -0.297 within seed SD 0.492) |

**Effect of the gap (macro-average over Lyso, TMRM, ROS)**

*ROC-AUC*

| Model | gap 0 min | gap 30 min | gap 60 min | change 0→60 min |
|---|---|---|---|---|
| Marker prior | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | +0% |
| Slope rule | 0.675 ± 0.000 | 0.627 ± 0.000 | 0.597 ± 0.000 | -12% |
| LightGBM | 0.784 ± 0.001 | 0.744 ± 0.001 | 0.723 ± 0.001 | -8% |
| Scratch GRU | 0.766 ± 0.019 | 0.719 ± 0.010 | 0.713 ± 0.011 | -7% |
| SSL-GRU | 0.766 ± 0.012 | 0.713 ± 0.029 | 0.683 ± 0.037 | -11% |

*PR-AUC lift*

| Model | gap 0 min | gap 30 min | gap 60 min | change 0→60 min |
|---|---|---|---|---|
| Marker prior | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | +0% |
| Slope rule | 2.30 ± 0.00 | 1.83 ± 0.00 | 1.60 ± 0.00 | -30% |
| LightGBM | 4.00 ± 0.08 | 3.14 ± 0.03 | 2.89 ± 0.03 | -28% |
| Scratch GRU | 3.46 ± 0.34 | 2.46 ± 0.05 | 2.57 ± 0.33 | -26% |
| SSL-GRU | 3.70 ± 0.49 | 2.73 ± 0.45 | 2.34 ± 0.68 | -37% |

## 4. Takeaways

- **The marker mix inflates pooled scores.** A model that only knows the marker reaches pooled ROC-AUC 0.789 but exactly 0.5 within every marker. Per-marker and macro-averaged results are the numbers to compare; the learned models reach macro ROC-AUC 0.77â€“0.78 at gap 0, against 0.68 for the slope rule.
- **Learned models carry real signal inside each marker.** At gap 0 every learned model has per-marker ROC-AUC of roughly 0.74â€“0.82 and PR-AUC lift of about 2.4 (Lyso) to 5.6 (TMRM), clearly above the slope rule and the marker prior. For ROS the absolute precision stays low (PR-AUC about 0.015 at a 0.45% positive rate), and the calibrated Brier skill score is about 0 for ROS and about 0.03 on average, so these are ranking scores more than usable probabilities.
- **SSL pretraining: no benefit detected.** SSL-GRU and scratch GRU are comparable at gap 0 in every marker, in ROC-AUC and lift (macro ROC-AUC 0.766 for both; differences are smaller than the seed SD). At 60 min SSL-GRU is nominally lower (0.683 Â± 0.037 vs 0.713 Â± 0.011), again within the noise of 3 seeds. With 3 seeds this means "no difference shown", not "no difference".
- **LightGBM on simple engineered features is a strong baseline.** It is higher than the GRUs in ROC-AUC for TMRM and ROS and for the macro average at gap 0 (0.784 vs 0.766), comparable in macro lift (4.00 vs 3.70 Â± 0.49 for SSL-GRU), and slightly lower than the GRUs for Lyso ROC-AUC. Its seed SD is much smaller because it uses far fewer random choices.
- **Predicting further ahead is harder.** Moving the horizon 30 and 60 min into the future lowers macro ROC-AUC by about 7â€“11% and macro lift by about 26â€“37% for all learned models, but every learned model stays above the marker prior and the slope rule up to 60 min. The ranking of models is not clearly different across gaps given the seed spread.

## 5. Limitations

- One cell line (Huh7); A549 is available but not used.
- Event labels come from curve fits (a threshold-based breakdown time), not from manual annotation; `-Inf`/`NaN` cells (30%) are excluded, so the evaluation covers cells with a clean fit. The TMRM fit semantics could not be fully reproduced from the published code.
- Few ROS events: 417 events in 2,538 cells, 231 positive test windows.
- Roughly 54 test units; neighbouring windows of one cell are strongly correlated, so the effective sample size is far below the window count.
- CPU-only runs on a laptop; 3 seeds per configuration, so seed SDs are themselves noisy.
- Normalisation is global per channel (arbitrary fluorescence units differ a lot between cells).

## 6. Next steps

- More seeds (5 or more) and confidence intervals over test units.
- Cross-cell-line test on A549 (train on Huh7, evaluate on A549 without retraining).
- TS2Vec-style contrastive pretraining as a stronger self-supervised baseline than next-frame prediction.
- Longer gaps (12 frames = 120 min), LSTM and equal-epoch scratch controls, per-unit bootstrap.
- Write up as a 4-page EMBC 2027 submission.

## 7. Files

- `results/per_marker_table.csv` (main table), `results/pooled_table.csv`, `*_numeric.csv` (separate mean/SD), `results/<experiment>/<model>/seed<N>/metrics.json` (per run).
- `figures/per_marker_bars.png`, `gap_sweep.png`, `gap_sweep_per_marker.png`, `label_check.png`, `pipeline_diagram.png`, `dataset_stats.png`.
- `splits/split_v1.json` (fixed unit split).
