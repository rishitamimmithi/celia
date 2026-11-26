**What helped, what did not (validation first, then test):**

- **Per-window z-score hurt the GRUs.** Both `gru_z` and `gru_z_marker` have a clearly lower validation macro PR-AUC than the raw-level GRUs (gap far larger than the seed SD), and they were still improving at the 20-epoch cap. Removing the absolute level seems to cost more than the removal of between-cell scale differences gains. For LightGBM the z-scored features added on top of the raw ones gave at most a very small gain.
- **Marker as input:** a small gain for LightGBM (validation macro PR-AUC up by more than the seed SD, mostly through ROS) and no detectable effect for the GRU (`gru_marker` vs `gru_base` comparable; for SSL-GRU the marker variant was nominally lower).
- **Richer LightGBM features** gave the largest validation gain of all variants; the best one is `lgb_rich_z_marker` (raw + z-scored features + marker).
- **Best neural variant on validation is `ssl_base`, i.e. the original SSL-GRU.** It is indistinguishable from `gru_marker` and `gru_base` (differences far inside the seed SD). Its re-run reproduces the earlier E2 SSL-GRU test numbers exactly, so the training is deterministic and the GRU side did not improve.
- **Ensemble:** the rank average of the best LightGBM and the best GRU did not beat the best LightGBM on validation, and on test it is comparable to or slightly below it. It is reported because it was asked for, not because it wins.
- **Final best model (by validation): the improved LightGBM.** On test it is above the original LightGBM by more than the seed SD in macro ROC-AUC and macro lift, but the margin is small, there are only 3 seeds, and the test split has 54 units, so no significance is claimed.

**Not done (time):** history of 30 frames for the best GRU; per-window z-score for SSL-GRU (`ssl_z`, `ssl_z_marker`, not run: the scratch-GRU result made them unlikely to win); improved GRU and ensemble at gaps 30 and 60 min (the machine was suspended for about 90 minutes during the run, so those runs were stopped; only the improved LightGBM was run at those gaps). The original models at all gaps are in the E2 tables.

**Evaluation hygiene:** test scores of every variant were written to disk when the variant was trained, but test metrics were computed only for the variants chosen on validation (`scripts/e5_select.py final`), once.
