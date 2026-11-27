# CELIA: results summary

Predicting whether an annotated single-cell event (LMP / MOMP / oxidative burst) occurs in the next 30 minutes from the preceding 200 minutes of a fluorescence trace. Huh7 cells, Zenodo 1418377.

> **Run status:** Old-label sensitivity runs finished (6 of 6). Improvement round: the machine was suspended for about 90 minutes, so SSL-GRU z-score variants, the 30-frame history, and the improved GRU and ensemble at gaps 30/60 min were not run (details in section 3b). Future-work round: runs were stopped twice because the laptop ran critically low on memory (about 13:18 and about 15:27). The edge benchmark finished; the A549-trained reference and the Selective-SSM are incomplete; bio-informed pretraining and the ODE-RNN were not run (details in section 3c).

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

**Sensitivity: old label policy (every non-finite = no event, nothing excluded), gap 0, censored**

| Model | Scope | ROC-AUC, old labels | ROC-AUC, clean labels | Seeds (old) |
|---|---|---|---|---|
| Scratch GRU | Lyso | 0.845 ± 0.003 | 0.766 ± 0.005 | 3 |
| Scratch GRU | TMRM | 0.711 ± 0.017 | 0.749 ± 0.027 | 3 |
| Scratch GRU | ROS | 0.724 ± 0.006 | 0.782 ± 0.026 | 3 |
| Scratch GRU | Macro-avg | 0.760 ± 0.008 | 0.766 ± 0.019 | 3 |
| SSL-GRU | Lyso | 0.844 ± 0.005 | 0.769 ± 0.006 | 3 |
| SSL-GRU | TMRM | 0.722 ± 0.005 | 0.742 ± 0.024 | 3 |
| SSL-GRU | ROS | 0.715 ± 0.012 | 0.787 ± 0.016 | 3 |
| SSL-GRU | Macro-avg | 0.760 ± 0.007 | 0.766 ± 0.012 | 3 |

## 3b. Improvements (selected on validation)

Variants tried at gap 0 (clean labels, censored, same fixed split): a per-window z-score of the level channel (the difference channel is divided by the same window std; dividing by the first frames' mean is unsafe because 8–25% of windows have a non-positive baseline after background subtraction), the marker (one-hot) as an extra input (concatenated to the GRU's last hidden state, or as a categorical LightGBM feature), richer LightGBM features (17 per level channel on the raw and the z-scored level), and a rank-average ensemble. Every choice used the validation macro PR-AUC (mean of Lyso, TMRM, ROS); test metrics were computed only for the chosen variants, once, from stored scores.

**Validation selection (mean ± SD over seeds):**

| Variant | Kind | Seeds | Val macro PR-AUC | Val macro ROC-AUC | Chosen |
|---|---|---|---|---|---|
| lgb_rich_z_marker | lgb | 3 | 0.113 ± 0.001 | 0.806 ± 0.002 | best LightGBM |
| lgb_rich_z | lgb | 3 | 0.111 ± 0.001 | 0.801 ± 0.001 |  |
| lgb_rich_marker | lgb | 3 | 0.111 ± 0.000 | 0.802 ± 0.001 |  |
| ensemble | ensemble | 3 | 0.110 ± 0.003 | 0.801 ± 0.004 | ensemble |
| lgb_rich | lgb | 3 | 0.110 ± 0.001 | 0.796 ± 0.001 |  |
| lgb_base_marker | lgb | 3 | 0.110 ± 0.002 | 0.795 ± 0.001 |  |
| lgb_base | lgb | 3 | 0.107 ± 0.001 | 0.788 ± 0.001 |  |
| ssl_base | ssl | 3 | 0.101 ± 0.006 | 0.780 ± 0.009 | best neural |
| gru_marker | gru | 3 | 0.101 ± 0.006 | 0.783 ± 0.015 |  |
| gru_base | gru | 3 | 0.100 ± 0.006 | 0.780 ± 0.016 |  |
| ssl_marker | ssl | 3 | 0.096 ± 0.008 | 0.774 ± 0.016 |  |
| gru_z_marker | gru | 3 | 0.085 ± 0.001 | 0.766 ± 0.000 |  |
| gru_z | gru | 3 | 0.084 ± 0.001 | 0.763 ± 0.002 |  |

Chosen on validation: neural **ssl_base**, LightGBM **lgb_rich_z_marker**, and their ensemble.

**Test, gap 0 — ROC-AUC** (original baselines vs chosen variants)

| Model | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|
| LightGBM | 0.754 ± 0.000 | 0.776 ± 0.002 | 0.820 ± 0.002 | 0.784 ± 0.001 |
| Scratch GRU | 0.766 ± 0.005 | 0.749 ± 0.027 | 0.782 ± 0.026 | 0.766 ± 0.019 |
| SSL-GRU | 0.769 ± 0.006 | 0.742 ± 0.024 | 0.787 ± 0.016 | 0.766 ± 0.012 |
| LightGBM (improved) | 0.762 ± 0.000 | 0.786 ± 0.004 | 0.830 ± 0.002 | 0.793 ± 0.002 |
| GRU (improved) | 0.769 ± 0.006 | 0.742 ± 0.024 | 0.787 ± 0.016 | 0.766 ± 0.012 |
| Ensemble (improved) | 0.769 ± 0.002 | 0.771 ± 0.012 | 0.824 ± 0.006 | 0.788 ± 0.005 |

**Test, gap 0 — PR-AUC lift** (original baselines vs chosen variants)

| Model | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|
| LightGBM | 2.41 ± 0.03 | 5.57 ± 0.15 | 4.02 ± 0.12 | 4.00 ± 0.08 |
| Scratch GRU | 2.44 ± 0.06 | 4.84 ± 0.55 | 3.09 ± 0.42 | 3.46 ± 0.34 |
| SSL-GRU | 2.48 ± 0.09 | 5.34 ± 0.90 | 3.28 ± 0.67 | 3.70 ± 0.49 |
| LightGBM (improved) | 2.43 ± 0.00 | 5.70 ± 0.11 | 4.42 ± 0.09 | 4.18 ± 0.05 |
| GRU (improved) | 2.48 ± 0.09 | 5.34 ± 0.90 | 3.28 ± 0.67 | 3.70 ± 0.49 |
| Ensemble (improved) | 2.48 ± 0.02 | 5.73 ± 0.65 | 4.28 ± 0.49 | 4.16 ± 0.38 |

**Test, gap 0 — PR-AUC** (original baselines vs chosen variants)

| Model | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|
| LightGBM | 0.180 ± 0.002 | 0.088 ± 0.002 | 0.018 ± 0.001 | 0.095 ± 0.001 |
| Scratch GRU | 0.183 ± 0.005 | 0.076 ± 0.009 | 0.014 ± 0.002 | 0.091 ± 0.005 |
| SSL-GRU | 0.186 ± 0.007 | 0.084 ± 0.014 | 0.015 ± 0.003 | 0.095 ± 0.005 |
| LightGBM (improved) | 0.181 ± 0.000 | 0.090 ± 0.002 | 0.020 ± 0.000 | 0.097 ± 0.001 |
| GRU (improved) | 0.186 ± 0.007 | 0.084 ± 0.014 | 0.015 ± 0.003 | 0.095 ± 0.005 |
| Ensemble (improved) | 0.185 ± 0.002 | 0.090 ± 0.010 | 0.019 ± 0.002 | 0.098 ± 0.005 |

**Test, gap 0 — Brier skill score** (original baselines vs chosen variants)

| Model | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|
| LightGBM | 0.058 ± 0.000 | 0.031 ± 0.001 | -0.001 ± 0.000 | 0.029 ± 0.000 |
| Scratch GRU | 0.062 ± 0.003 | 0.025 ± 0.005 | -0.004 ± 0.004 | 0.028 ± 0.004 |
| SSL-GRU | 0.063 ± 0.005 | 0.027 ± 0.007 | -0.000 ± 0.002 | 0.030 ± 0.003 |
| LightGBM (improved) | 0.060 ± 0.000 | 0.036 ± 0.000 | 0.008 ± 0.000 | 0.035 ± 0.000 |
| GRU (improved) | 0.063 ± 0.005 | 0.027 ± 0.007 | -0.000 ± 0.002 | 0.030 ± 0.003 |
| Ensemble (improved) | 0.058 ± 0.001 | 0.029 ± 0.004 | 0.003 ± 0.002 | 0.030 ± 0.002 |

**Chosen variants versus the original baselines, gap 0, macro-average** ("comparable" = difference within the larger seed SD; no significance claimed)

| Improved | vs original | Metric | Result |
|---|---|---|---|
| LightGBM (improved) | LightGBM | ROC-AUC | LightGBM (improved) higher (Δ +0.009 vs seed SD 0.002) |
| LightGBM (improved) | LightGBM | Lift | LightGBM (improved) higher (Δ +0.183 vs seed SD 0.075) |
| LightGBM (improved) | Scratch GRU | ROC-AUC | LightGBM (improved) higher (Δ +0.027 vs seed SD 0.019) |
| LightGBM (improved) | Scratch GRU | Lift | LightGBM (improved) higher (Δ +0.725 vs seed SD 0.338) |
| LightGBM (improved) | SSL-GRU | ROC-AUC | LightGBM (improved) higher (Δ +0.027 vs seed SD 0.012) |
| LightGBM (improved) | SSL-GRU | Lift | comparable (Δ +0.480 within seed SD 0.492) |
| GRU (improved) | LightGBM | ROC-AUC | LightGBM higher (Δ -0.018 vs seed SD 0.012) |
| GRU (improved) | LightGBM | Lift | comparable (Δ -0.297 within seed SD 0.492) |
| GRU (improved) | Scratch GRU | ROC-AUC | comparable (Δ +0.000 within seed SD 0.019) |
| GRU (improved) | Scratch GRU | Lift | comparable (Δ +0.245 within seed SD 0.492) |
| GRU (improved) | SSL-GRU | ROC-AUC | comparable (Δ +0.000 within seed SD 0.012) |
| GRU (improved) | SSL-GRU | Lift | comparable (Δ +0.000 within seed SD 0.492) |
| Ensemble (improved) | LightGBM | ROC-AUC | comparable (Δ +0.005 within seed SD 0.005) |
| Ensemble (improved) | LightGBM | Lift | comparable (Δ +0.163 within seed SD 0.383) |
| Ensemble (improved) | Scratch GRU | ROC-AUC | Ensemble (improved) higher (Δ +0.023 vs seed SD 0.019) |
| Ensemble (improved) | Scratch GRU | Lift | Ensemble (improved) higher (Δ +0.705 vs seed SD 0.383) |
| Ensemble (improved) | SSL-GRU | ROC-AUC | Ensemble (improved) higher (Δ +0.022 vs seed SD 0.012) |
| Ensemble (improved) | SSL-GRU | Lift | comparable (Δ +0.460 within seed SD 0.492) |

**Improved models at larger gaps (macro-average, test)**

*ROC-AUC*

| Model | gap 0 min | gap 30 min | gap 60 min |
|---|---|---|---|
| LightGBM (improved) | 0.793 ± 0.002 | 0.763 ± 0.002 | 0.743 ± 0.004 |
| GRU (improved) | 0.766 ± 0.012 | n/a | n/a |
| Ensemble (improved) | 0.788 ± 0.005 | n/a | n/a |
| LightGBM (original) | 0.784 ± 0.001 | 0.744 ± 0.001 | 0.723 ± 0.001 |
| Scratch GRU (original) | 0.766 ± 0.019 | 0.719 ± 0.010 | 0.713 ± 0.011 |
| SSL-GRU (original) | 0.766 ± 0.012 | 0.713 ± 0.029 | 0.683 ± 0.037 |

*PR-AUC lift*

| Model | gap 0 min | gap 30 min | gap 60 min |
|---|---|---|---|
| LightGBM (improved) | 4.18 ± 0.05 | 3.65 ± 0.14 | 3.07 ± 0.09 |
| GRU (improved) | 3.70 ± 0.49 | n/a | n/a |
| Ensemble (improved) | 4.16 ± 0.38 | n/a | n/a |
| LightGBM (original) | 4.00 ± 0.08 | 3.14 ± 0.03 | 2.89 ± 0.03 |
| Scratch GRU (original) | 3.46 ± 0.34 | 2.46 ± 0.05 | 2.57 ± 0.33 |
| SSL-GRU (original) | 3.70 ± 0.49 | 2.73 ± 0.45 | 2.34 ± 0.68 |

**What helped, what did not (validation first, then test):**

- **Per-window z-score hurt the GRUs.** Both `gru_z` and `gru_z_marker` have a clearly lower validation macro PR-AUC than the raw-level GRUs (gap far larger than the seed SD), and they were still improving at the 20-epoch cap. Removing the absolute level seems to cost more than the removal of between-cell scale differences gains. For LightGBM the z-scored features added on top of the raw ones gave at most a very small gain.
- **Marker as input:** a small gain for LightGBM (validation macro PR-AUC up by more than the seed SD, mostly through ROS) and no detectable effect for the GRU (`gru_marker` vs `gru_base` comparable; for SSL-GRU the marker variant was nominally lower).
- **Richer LightGBM features** gave the largest validation gain of all variants; the best one is `lgb_rich_z_marker` (raw + z-scored features + marker).
- **Best neural variant on validation is `ssl_base`, i.e. the original SSL-GRU.** It is indistinguishable from `gru_marker` and `gru_base` (differences far inside the seed SD). Its re-run reproduces the earlier E2 SSL-GRU test numbers exactly, so the training is deterministic and the GRU side did not improve.
- **Ensemble:** the rank average of the best LightGBM and the best GRU did not beat the best LightGBM on validation, and on test it is comparable to or slightly below it. It is reported because it was asked for, not because it wins.
- **Final best model (by validation): the improved LightGBM.** On test it is above the original LightGBM by more than the seed SD in macro ROC-AUC and macro lift, but the margin is small, there are only 3 seeds, and the test split has 54 units, so no significance is claimed.

**Not done (time):** history of 30 frames for the best GRU; per-window z-score for SSL-GRU (`ssl_z`, `ssl_z_marker`, not run: the scratch-GRU result made them unlikely to win); improved GRU and ensemble at gaps 30 and 60 min (the machine was suspended for about 90 minutes during the run, so those runs were stopped; only the improved LightGBM was run at those gaps). The original models at all gaps are in the E2 tables.

**Evaluation hygiene:** test scores of every variant were written to disk when the variant was trained, but test metrics were computed only for the variants chosen on validation (`scripts/e5_select.py final`), once.

## 3c. Future work from the previous evaluation: status

Split `split_v1` (A549: its own unit split made the same way), clean labels, censored windows, gap 0. Choices were made on validation macro PR-AUC only; each final model was scored on test once. "Comparable" means the difference is within the larger seed SD; no significance is claimed.

| # | Item | Status | What was run | Key number | Result in words |
|---|---|---|---|---|---|
| 1 | Multi-cell-line validation (A549) | Partly | A549 loaded and checked; Huh7 models scored on all A549 windows (9/9 runs); A549-trained reference (6/9 runs; seeds: LightGBM (improved) 3, SSL-GRU 1, Scratch GRU 2) | Huh7→A549 macro ROC-AUC, best LightGBM (improved): 0.748 ± 0.001; same A549 test units: transfer 0.739 ± 0.001 vs trained on A549 0.777 ± 0.000 | on Huh7 itself the same model reaches 0.793 ± 0.002; on the same test units the transferred model is lower than A549 training (Δ -0.038, seed SD 0.001). Not finished: runs were stopped because the laptop ran critically low on memory (about 13:18, and again about 15:27) |
| 2 | Adaptive (learned) fusion | Done | Per-marker logistic regression on improved LightGBM + SSL-GRU scores, fitted on validation | test macro ROC-AUC 0.795 ± 0.001, lift 4.34 ± 0.19 | ROC-AUC: only marginally above LightGBM alone (Δ +0.0020, about one seed SD 0.0019): treat as comparable; only marginally above rank average (Δ +0.0064, about one seed SD 0.0055): treat as comparable. Lift: comparable to LightGBM alone (Δ +0.16, seed SD 0.19). Validation macro PR-AUC 0.1113 ± 0.0017 (out of fold) vs 0.1129 ± 0.0013 for LightGBM alone, so validation does not favour the stack |
| 3 | Edge-readiness benchmark | Done | LightGBM, SSL-GRU float32, INT8 and ONNX; size and 1-thread latency (median of 200 runs) | INT8 vs float32: 18.7 vs 54.9 KB; 1 window 1.74 vs 0.47 ms; test macro ROC-AUC change -0.026 | INT8 is 2.9× smaller, 3.7× slower on one window and 1.3× faster on a batch of 1024, and loses ROC-AUC (validation change -0.030 to -0.017 over 3 seeds). ONNX float32 keeps ROC-AUC and is 10.3× faster on one window, 1.5× slower on a batch of 1024. Laptop CPU proxy; Raspberry Pi deployment not performed |
| 4 | Mamba-style selective state-space model | Partly | Selective-SSM (Mamba-style, not official Mamba-2), 13,225 parameters, same protocol as the GRU; 1 of 2 seeds finished (3 originally planned) | test macro ROC-AUC 0.617, lift 1.97 | lower than scratch GRU (Δ -0.149, seed SD 0.019); single seed, so its own spread is unknown. Not finished: runs were stopped because the laptop ran critically low on memory (about 13:18, and again about 15:27) |
| 5 | Bio-informed self-supervised pretraining | Not done | Code written (3 pretraining variants), 1-epoch smoke run only | n/a | no result. Not finished: runs were stopped because the laptop ran critically low on memory (about 13:18, and again about 15:27) |
| 6 | Neural ODE | Not done | ODE-RNN (continuous-time GRU): code written, 1-epoch smoke run only | n/a | no result. Not finished: runs were stopped because the laptop ran critically low on memory (about 13:18, and again about 15:27) |
| 7 | Full end-to-end CELIA integration | Not done | Not attempted | n/a | future work: needs every component validated first |
| 8 | Physical Raspberry Pi deployment | Not done | Not attempted | n/a | future work: no hardware; the edge benchmark is a laptop-CPU proxy |
| 9 | Official Mamba-2 | Not done | Not attempted | n/a | future work: needs CUDA kernels; the selective SSM above is a Mamba-style substitute |

**Cross-cell-line results (macro-average and per marker)**

*ROC-AUC*

| Model | Train → test | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|---|
| LightGBM (improved) | Huh7 → Huh7 | 0.762 ± 0.000 | 0.786 ± 0.004 | 0.830 ± 0.002 | 0.793 ± 0.002 |
| LightGBM (improved) | Huh7 → A549 (all windows) | 0.780 ± 0.003 | 0.719 ± 0.001 | 0.744 ± 0.001 | 0.748 ± 0.001 |
| LightGBM (improved) | Huh7 → A549 (A549 test units) | 0.767 ± 0.004 | 0.719 ± 0.001 | 0.732 ± 0.001 | 0.739 ± 0.001 |
| LightGBM (improved) | A549 → A549 (A549 test units) | 0.830 ± 0.000 | 0.747 ± 0.001 | 0.753 ± 0.000 | 0.777 ± 0.000 |
| SSL-GRU | Huh7 → Huh7 | 0.769 ± 0.006 | 0.742 ± 0.024 | 0.787 ± 0.016 | 0.766 ± 0.012 |
| SSL-GRU | Huh7 → A549 (all windows) | 0.773 ± 0.001 | 0.709 ± 0.004 | 0.726 ± 0.009 | 0.736 ± 0.002 |
| SSL-GRU | Huh7 → A549 (A549 test units) | 0.754 ± 0.001 | 0.708 ± 0.005 | 0.721 ± 0.010 | 0.728 ± 0.002 |
| SSL-GRU | A549 → A549 (A549 test units) | 0.821 | 0.738 | 0.740 | 0.766 |
| Scratch GRU | Huh7 → Huh7 | 0.766 ± 0.005 | 0.749 ± 0.027 | 0.782 ± 0.026 | 0.766 ± 0.019 |
| Scratch GRU | Huh7 → A549 (all windows) | 0.767 ± 0.010 | 0.711 ± 0.011 | 0.733 ± 0.008 | 0.737 ± 0.009 |
| Scratch GRU | Huh7 → A549 (A549 test units) | 0.745 ± 0.013 | 0.711 ± 0.007 | 0.725 ± 0.011 | 0.727 ± 0.010 |
| Scratch GRU | A549 → A549 (A549 test units) | 0.818 ± 0.004 | 0.736 ± 0.002 | 0.735 ± 0.011 | 0.763 ± 0.006 |

*PR-AUC*

| Model | Train → test | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|---|
| LightGBM (improved) | Huh7 → Huh7 | 0.181 ± 0.000 | 0.090 ± 0.002 | 0.020 ± 0.000 | 0.097 ± 0.001 |
| LightGBM (improved) | Huh7 → A549 (all windows) | 0.079 ± 0.004 | 0.090 ± 0.001 | 0.048 ± 0.000 | 0.072 ± 0.002 |
| LightGBM (improved) | Huh7 → A549 (A549 test units) | 0.071 ± 0.003 | 0.092 ± 0.002 | 0.048 ± 0.001 | 0.070 ± 0.002 |
| LightGBM (improved) | A549 → A549 (A549 test units) | 0.141 ± 0.000 | 0.122 ± 0.001 | 0.058 ± 0.001 | 0.107 ± 0.000 |
| SSL-GRU | Huh7 → Huh7 | 0.186 ± 0.007 | 0.084 ± 0.014 | 0.015 ± 0.003 | 0.095 ± 0.005 |
| SSL-GRU | Huh7 → A549 (all windows) | 0.077 ± 0.001 | 0.081 ± 0.001 | 0.043 ± 0.002 | 0.067 ± 0.001 |
| SSL-GRU | Huh7 → A549 (A549 test units) | 0.067 ± 0.001 | 0.083 ± 0.001 | 0.043 ± 0.003 | 0.064 ± 0.001 |
| SSL-GRU | A549 → A549 (A549 test units) | 0.132 | 0.114 | 0.047 | 0.098 |
| Scratch GRU | Huh7 → Huh7 | 0.183 ± 0.005 | 0.076 ± 0.009 | 0.014 ± 0.002 | 0.091 ± 0.005 |
| Scratch GRU | Huh7 → A549 (all windows) | 0.079 ± 0.010 | 0.081 ± 0.004 | 0.044 ± 0.003 | 0.068 ± 0.005 |
| Scratch GRU | Huh7 → A549 (A549 test units) | 0.067 ± 0.009 | 0.081 ± 0.004 | 0.043 ± 0.004 | 0.064 ± 0.005 |
| Scratch GRU | A549 → A549 (A549 test units) | 0.128 ± 0.004 | 0.114 ± 0.002 | 0.046 ± 0.004 | 0.096 ± 0.003 |

*PR-AUC lift*

| Model | Train → test | Lyso | TMRM | ROS | Macro-avg |
|---|---|---|---|---|---|
| LightGBM (improved) | Huh7 → Huh7 | 2.43 ± 0.00 | 5.70 ± 0.11 | 4.42 ± 0.09 | 4.18 ± 0.05 |
| LightGBM (improved) | Huh7 → A549 (all windows) | 2.61 ± 0.12 | 2.16 ± 0.03 | 2.77 ± 0.01 | 2.51 ± 0.05 |
| LightGBM (improved) | Huh7 → A549 (A549 test units) | 2.38 ± 0.11 | 2.13 ± 0.04 | 2.77 ± 0.03 | 2.43 ± 0.05 |
| LightGBM (improved) | A549 → A549 (A549 test units) | 4.76 ± 0.01 | 2.85 ± 0.01 | 3.33 ± 0.05 | 3.64 ± 0.01 |
| SSL-GRU | Huh7 → Huh7 | 2.48 ± 0.09 | 5.34 ± 0.90 | 3.28 ± 0.67 | 3.70 ± 0.49 |
| SSL-GRU | Huh7 → A549 (all windows) | 2.55 ± 0.03 | 1.96 ± 0.02 | 2.49 ± 0.13 | 2.33 ± 0.05 |
| SSL-GRU | Huh7 → A549 (A549 test units) | 2.25 ± 0.03 | 1.92 ± 0.03 | 2.46 ± 0.15 | 2.21 ± 0.05 |
| SSL-GRU | A549 → A549 (A549 test units) | 4.47 | 2.64 | 2.72 | 3.28 |
| Scratch GRU | Huh7 → Huh7 | 2.44 ± 0.06 | 4.84 ± 0.55 | 3.09 ± 0.42 | 3.46 ± 0.34 |
| Scratch GRU | Huh7 → A549 (all windows) | 2.59 ± 0.32 | 1.96 ± 0.10 | 2.53 ± 0.17 | 2.36 ± 0.16 |
| Scratch GRU | Huh7 → A549 (A549 test units) | 2.27 ± 0.31 | 1.89 ± 0.08 | 2.45 ± 0.21 | 2.21 ± 0.16 |
| Scratch GRU | A549 → A549 (A549 test units) | 4.33 ± 0.14 | 2.66 ± 0.04 | 2.66 ± 0.24 | 3.22 ± 0.14 |

**A549 data (markers shared with Huh7: Lyso, TMRM, ROS; clean label policy)**

| Marker | Cells | Event | No event (+Inf) | −Inf | NaN | Kept | Median event time (h): A549 / Huh7 |
|---|---|---|---|---|---|---|---|
| Lyso | 13983 | 6843 | 1615 | 2406 | 3119 | 8458 | 11.1 / 7.2 |
| TMRM | 10406 | 6577 | 517 | 821 | 2491 | 7094 | 10.7 / 13.1 |
| ROS | 9981 | 4631 | 3101 | 1233 | 1016 | 7732 | 11.2 / 17.6 |

- Same file layout, 7-column STATE files and 10-minute sampling; event frame = hours × 6 − 1. Unlike Huh7, recordings differ in length (frames: number of files — 132: 10, 133: 12, 144: 158, 172: 16, 173: 46, 180: 1652, 181: 50), which the loader now allows.
- Positive rates differ between the test sets (TMRM: Huh7 1.6%, A549 4.3%), so PR-AUC and lift are comparable only between rows scored on the same windows; ROC-AUC is less affected.
- 1,354 experimental units; 1,730,093 windows, 47,917 positives. Other markers present only in A549 (casp, pi, psiva, toto, toto3) were not used.
- Event-time convention: aligned on the fitted event time, the median trace turns down at time 0 in both cell lines for all three markers (`figures/a549_event_alignment.png`).
- Median raw intensity A549 / Huh7: Lyso 42.7 / 59.5, TMRM 8.6 / 13.8, ROS 10.5 / 9.9.
- A549 split (`splits/a549_split_v1.json`): train 866 units, 1,104,428 windows, 30,253 positives; val 217 units, 285,489 windows, 8,058 positives; test 271 units, 340,176 windows, 9,606 positives.

- A549-trained GRUs, same 20-epoch cap as on Huh7: best epochs 20, 9, 17; runs at or near the cap may still have been improving.

- The Huh7 weights were not stored in the earlier runs, so the three transfer models were retrained with the same code and seeds (two CPU threads instead of four for the GRUs). Largest absolute change in validation macro PR-AUC against the original runs: gru_base 0.0000, lgb_rich_z_marker 0.0000, ssl_base 0.0000.

**Edge-readiness table — laptop CPU proxy; Raspberry Pi deployment not performed** (1 thread, median of 200 runs, from raw window to score)

| Model | Size (KB) | 1 window (ms), median / p95 | Batch of 1024 (ms), median / p95 | Test macro ROC-AUC (3 seeds) | Change vs float32 |
|---|---|---|---|---|---|
| Improved LightGBM | 309.5 | 0.376 / 1.095 | 8.9 / 14.4 | 0.7926 ± 0.0019 | – |
| SSL-GRU float32 | 54.9 | 0.467 / 1.064 | 19.7 / 39.5 | 0.7660 ± 0.0119 | +0.0000 |
| SSL-GRU INT8 (dynamic) | 18.7 | 1.742 / 2.742 | 15.4 / 33.3 | 0.7398 ± 0.0045 | -0.0262 |
| SSL-GRU float32 ONNX | 53.8 | 0.045 / 0.054 | 29.9 / 45.6 | 0.7660 ± 0.0119 | +0.0000 |

Size and latency use the seed-0 models. LightGBM latency includes feature computation, GRU latency includes input normalisation. Other applications were open on the laptop during timing, so the 95th percentiles are well above some medians.
- Cross-check on validation windows (`int8_validation.csv`, engine `onednn`): mean change in macro ROC-AUC GRU and linear head -0.0228, GRU only -0.0228, linear head only +0.0000.

**Selective-SSM, seed 0.** The training loss was unstable (between 0.97 and 1.57 across 10 epochs); no gradient clipping or learning-rate tuning was applied. Seed 1 was interrupted by the second stop and has no result.

## 4. Takeaways

- **The marker mix inflates pooled scores.** A model that only knows the marker reaches pooled ROC-AUC 0.789 but exactly 0.5 within every marker. Per-marker and macro-averaged results are the numbers to compare; the learned models reach macro ROC-AUC 0.77â€“0.78 at gap 0, against 0.68 for the slope rule.
- **Learned models carry real signal inside each marker.** At gap 0 every learned model has per-marker ROC-AUC of roughly 0.74â€“0.82 and PR-AUC lift of about 2.4 (Lyso) to 5.6 (TMRM), clearly above the slope rule and the marker prior. For ROS the absolute precision stays low (PR-AUC about 0.015 at a 0.45% positive rate), and the calibrated Brier skill score is about 0 for ROS and about 0.03 on average, so these are ranking scores more than usable probabilities.
- **SSL pretraining: no benefit detected.** SSL-GRU and scratch GRU are comparable at gap 0 in every marker, in ROC-AUC and lift (macro ROC-AUC 0.766 for both; differences are smaller than the seed SD). At 60 min SSL-GRU is nominally lower (0.683 Â± 0.037 vs 0.713 Â± 0.011), again within the noise of 3 seeds. With 3 seeds this means "no difference shown", not "no difference".
- **LightGBM on simple engineered features is a strong baseline.** It is higher than the GRUs in ROC-AUC for TMRM and ROS and for the macro average at gap 0 (0.784 vs 0.766), comparable in macro lift (4.00 vs 3.70 Â± 0.49 for SSL-GRU), and slightly lower than the GRUs for Lyso ROC-AUC. Its seed SD is much smaller because it uses far fewer random choices.
- **Predicting further ahead is harder.** Moving the horizon 30 and 60 min into the future lowers macro ROC-AUC by about 7â€“11% and macro lift by about 26â€“37% for all learned models, but every learned model stays above the marker prior and the slope rule up to 60 min. The ranking of models is not clearly different across gaps given the seed spread.
- **Improvement round (chosen on validation).** Per-window z-scoring did not help the GRUs, marker input and richer features helped LightGBM a little, and the best neural variant on validation is the original SSL-GRU. The improved LightGBM is the best model by validation and is above the original LightGBM by a small margin (more than the seed SD, 3 seeds, 54 test units). See section 3b.
- **Second cell line (A549).** Huh7-trained models keep ranking signal on A549 without retraining. Compared with their Huh7 test results, Lyso holds up while TMRM and ROS are lower; on the same A549 test units, training on A549 is better for all three markers, most clearly for Lyso. Learned fusion of LightGBM and SSL-GRU is effectively on a par with LightGBM alone. See section 3c.
- **Edge benchmark (laptop CPU proxy; Raspberry Pi deployment not performed).** INT8 dynamic quantisation shrinks the SSL-GRU about 3Ã— (18.7 vs 54.9 KB) but is slower on a single window and lowers test macro ROC-AUC by 0.026, also visible on validation, so it is not a free gain here. The float32 ONNX export keeps accuracy and is the fastest for a single window.
- **Selective-SSM (Mamba-style, not official Mamba-2), 1 seed.** Clearly below the GRUs on test in this untuned run, with an unstable training loss; one seed is not enough to judge the architecture.

## 5. Limitations

- Model development used Huh7 only; A549 serves as a second cell line from the same study and lab, so it is not an independent external validation.
- Event labels come from curve fits (a threshold-based breakdown time), not from manual annotation; `-Inf`/`NaN` cells (30%) are excluded, so the evaluation covers cells with a clean fit. The TMRM fit semantics could not be fully reproduced from the published code.
- Few ROS events: 417 events in 2,538 cells, 231 positive test windows.
- Roughly 54 test units; neighbouring windows of one cell are strongly correlated, so the effective sample size is far below the window count.
- CPU-only runs on a laptop; 3 seeds per configuration, so seed SDs are themselves noisy.
- Normalisation is global per channel (arbitrary fluorescence units differ a lot between cells).

## 6. Next steps

- More seeds (5 or more) and confidence intervals over test units.
- Domain adaptation or per-recording calibration for the Huh7 → A549 transfer; data from another lab.
- End-to-end CELIA integration (after each component is validated), deployment on a physical Raspberry Pi, and the official Mamba-2 on a CUDA machine.
- TS2Vec-style contrastive pretraining as a stronger self-supervised baseline than next-frame prediction.
- Longer gaps (12 frames = 120 min), LSTM and equal-epoch scratch controls, per-unit bootstrap.
- Write up as a 4-page EMBC 2027 submission.

## 7. Files

- `results/per_marker_table.csv` (main table), `results/pooled_table.csv`, `*_numeric.csv` (separate mean/SD), `results/<experiment>/<model>/seed<N>/metrics.json` (per run).
- `figures/per_marker_bars.png`, `gap_sweep.png`, `gap_sweep_per_marker.png`, `label_check.png`, `pipeline_diagram.png`, `dataset_stats.png`.
- `splits/split_v1.json` (fixed unit split); `splits/a549_split_v1.json` (A549 units).
- Future-work round: `results/E6_*/`, `results/E6_a549_transfer/a549_table.csv`, `figures/a549_transfer.png`, `figures/future_work_results.png`, `figures/a549_event_alignment.png`.
