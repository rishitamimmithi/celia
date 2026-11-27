# CELIA

Leakage-free prediction of single-cell events from fluorescence time traces. For each cell, a window of the
last 20 frames (10 min per frame) is used to predict whether the annotated event (lysosomal membrane
permeabilisation, mitochondrial outer membrane permeabilisation or an oxidative burst) occurs in the next
3 frames (30 min), optionally after a gap of 30 or 60 min. Models: GRU with and without next-frame
pretraining, LightGBM on engineered features, a slope rule and a marker-prior reference.

## Data

Zenodo record 1418377 (Murschhauser et al., *Communications Biology* 2019, doi 10.1038/s42003-019-0282-0).
Models are developed on Huh7 cells; A549 cells from the same record (`data/Data_A549/`, Lyso, TMRM and ROS)
are used as a second cell line. Event times come from the authors' curve fits (code: Zenodo 1418465,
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

# second cell line and further models (results/E6_*)
python -m celia.a549 split           # once: splits/a549_split_v1.json (already in the repository)
python -m celia.a549 check           # A549 format checks and counts
python scripts/run_e6.py --workers 1 --threads 2 --stop 23:00   # queue in scripts/e6_jobs.py; resumable
python -m celia.fusion               # learned fusion (needs the E5 scores)
python -m celia.edge                 # size / latency / INT8 / ONNX benchmark (laptop CPU proxy)
python scripts/edge_val_check.py     # INT8 effect on validation windows
python -m celia.biossl final         # choose the bio-informed pretraining on validation, test it once
python scripts/a549_alignment.py     # event-time convention check across cell lines
python scripts/e6_report.py          # a549_transfer.png, future_work_results.png, A549 table
python scripts/report.py && python scripts/make_summary.py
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
- `celia/a549.py` second cell line (variable recording length, windows built on demand, its own unit split);
  `celia/e6.py` transfer and A549-trained runs; `celia/fusion.py` learned fusion; `celia/edge.py` size/latency
  benchmark; `celia/arch.py` selective state-space and ODE-RNN cores; `celia/biossl.py` bio-informed pretraining.
- `configs/` experiment configs (`e2_gap{0,3,6}`, `sens_old_gap0`); `scripts/` runners, report and figure scripts.
- `splits/split_v1.json` the fixed split of the 270 experimental units (173 train, 43 val, 54 test). It is
  created once and never regenerated. `splits/a549_split_v1.json` is the corresponding split of the A549 units.

## Results

- `results/SUMMARY.md` summary of the dataset, the audit findings and the results.
- `results/per_marker_table.csv` main table (Lyso, TMRM, ROS and macro-average; mean ± SD over seeds),
  `results/pooled_table.csv` pooled metrics with the marker prior as reference row; `*_numeric.csv` hold
  separate mean and SD columns.
- `results/<experiment>/<model>/seed<N>/metrics.json` one file per run.
- `results/E5_improve/val_selection.csv` validation macro PR-AUC / ROC-AUC of every improvement variant
  (mean ± SD over seeds), `selection.json` the chosen variants; test metrics only for the chosen ones in
  `results/E5_improve*/<model>/seed<N>/metrics.json` (models `improved_gru`, `improved_lgbm`, `improved_ensemble`).
- `results/E6_a549_transfer/` (Huh7 models on A549, no retraining), `E6_a549_ref/` (trained on A549),
  `E6_fusion/`, `E6_edge/edge_table.csv` (**laptop CPU proxy; Raspberry Pi deployment not performed**),
  `E6_ssm/` (Selective-SSM, Mamba-style, not official Mamba-2), `E6_biossl/`, `E6_ode/`.
  The status table in section 3c of the summary says which of these have been run; folders for unfinished items
  do not exist yet.
- `figures/` `a549_transfer.png`, `future_work_results.png`, `a549_event_alignment.png`, `improvement_bars.png`, `per_marker_bars.png`, `gap_sweep.png`, `gap_sweep_per_marker.png`, `label_check.png`,
  `pipeline_diagram.png`, `dataset_stats.png`.

## Evaluation protocol

All windows of a unit stay in one split. Normalisation statistics come from the training split only; the
validation split selects the checkpoint, the slope-rule parameters and the Platt calibration; the test split
is evaluated once. Default labels (`clean`): finite fitted event time is an event, `+Inf` is no event, and
`-Inf` / `NaN` cells are excluded. Windows after the event are dropped (censoring).
