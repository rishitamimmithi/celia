# CELIA

Leakage-free prediction of single-cell events from fluorescence time traces. For each cell, a window of the
last 20 frames (10 min per frame) is used to predict whether the annotated event (lysosomal membrane
permeabilisation, mitochondrial outer membrane permeabilisation or an oxidative burst) occurs in the next
3 frames (30 min), optionally after a gap of 30 or 60 min. Models: GRU with and without next-frame
pretraining, LightGBM on engineered features, a slope rule and a marker-prior reference.

## Data

Zenodo record 1418377 (Murschhauser et al., *Communications Biology* 2019, doi 10.1038/s42003-019-0282-0),
Huh7 cells only. Event times come from the authors' curve fits (code: Zenodo 1418465,
`SoftmatterLMU-RaedlerGroup/cell-event-fit`). The data are not part of this repository; put them in
`data/Data_Huh7/` (`Raw/` and `Fitted/` folders).

## Reproduce

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m celia.data                 # file/cell/event counts under both label policies
python -m celia.windows              # window sanity check (1,410,308 windows, 11,047 positives)
python scripts/run_all.py            # all experiments; resumable (skips finished runs)
python scripts/report.py             # tables and result figures
python scripts/static_figs.py        # dataset_stats.png, pipeline_diagram.png
python scripts/label_check.py        # label_check.png
python scripts/make_summary.py       # results/SUMMARY.md

# improvement round (chosen on validation, results/E5_improve/)
python scripts/run_e5.py --variants gru_base gru_z gru_marker gru_z_marker lgb_base lgb_rich lgb_rich_z     lgb_base_marker lgb_rich_marker lgb_rich_z_marker ssl_base ssl_marker --seeds 0 1 2
python scripts/e5_select.py select   # val_selection.csv, selection.json
python scripts/e5_select.py final    # test metrics for the chosen variants + ensemble (gap 0)
python scripts/e5_figs.py            # figures/improvement_bars.png
```

A single run: `python -m celia.train --config configs/e2_gap0.yaml --model ssl_gru --seed 0`
(add `--smoke` for a 10-unit, 1-epoch check). Models: `ssl_gru`, `scratch_gru`, `lightgbm`, `slope`,
`marker_prior`. The code runs unchanged on CPU or GPU.

## Layout

- `celia/data.py` loading, event frames and label policies; `celia/windows.py` windows and cache;
  `celia/splits.py` unit-level split; `celia/models.py`, `celia/baselines.py`, `celia/metrics.py`,
  `celia/train.py` training and evaluation.
- `celia/improve.py` improvement variants (per-window z-score, marker input, richer LightGBM features) and
  `scripts/run_e5.py`, `scripts/e5_select.py`, `scripts/e5_figs.py` for running, selecting on validation and plotting.
- `configs/` experiment configs (`e2_gap{0,3,6}`, `sens_old_gap0`); `scripts/` runners, report and figure scripts.
- `splits/split_v1.json` the fixed split of the 270 experimental units (173 train, 43 val, 54 test). It is
  created once and never regenerated.

## Results

- `results/SUMMARY.md` summary of the dataset, the audit findings and the results.
- `results/per_marker_table.csv` main table (Lyso, TMRM, ROS and macro-average; mean ± SD over seeds),
  `results/pooled_table.csv` pooled metrics with the marker prior as reference row; `*_numeric.csv` hold
  separate mean and SD columns.
- `results/<experiment>/<model>/seed<N>/metrics.json` one file per run.
- `results/E5_improve/val_selection.csv` validation macro PR-AUC / ROC-AUC of every improvement variant
  (mean ± SD over seeds), `selection.json` the chosen variants; test metrics only for the chosen ones in
  `results/E5_improve*/<model>/seed<N>/metrics.json` (models `improved_gru`, `improved_lgbm`, `improved_ensemble`).
- `figures/` `improvement_bars.png`, `per_marker_bars.png`, `gap_sweep.png`, `gap_sweep_per_marker.png`, `label_check.png`,
  `pipeline_diagram.png`, `dataset_stats.png`.

## Evaluation protocol

All windows of a unit stay in one split. Normalisation statistics come from the training split only; the
validation split selects the checkpoint, the slope-rule parameters and the Platt calibration; the test split
is evaluated once. Default labels (`clean`): finite fitted event time is an event, `+Inf` is no event, and
`-Inf` / `NaN` cells are excluded. Windows after the event are dropped (censoring).
