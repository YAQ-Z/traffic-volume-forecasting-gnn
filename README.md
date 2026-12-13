# Traffic volume forecasting in the San Francisco Bay Area

How much do nearby stations help predict the next 15 minutes of traffic? This project forecasts vehicle counts at Caltrans District 4 stations. The GNN compares each station’s recent flow with its own history over the past 30 days, then exchanges messages about recent changes with nearby stations. Training-period data determine which neighbors receive the most weight. The station-only control uses the same temporal model with neighbor messages disabled.

## Data and environment

Download the District 4 annual flow files and station metadata from [EvoXXLTraffic on Hugging Face](https://huggingface.co/datasets/yind7/EvoXXLTraffic). Extract or arrange the inputs as follows. Each annual CSV has a local-time `Timestamp` column and one column per station ID. The metadata file is tab-separated.

```text
data/
  pems04/pems04_2015_flow.csv
  ...
  pems04/pems04_2025_flow.csv
  metadata_snapshots/d04/d04_text_meta_2022_12_13.txt
```

The full run was developed on macOS with Python 3.12 and Apple Clang. The feature cache uses the macOS Compression library. From the repository root:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock.txt
sh run.sh prepare
sh run.sh train
sh run.sh evaluate
```

Set `S04_DATA_DIR` to the parent of `pems04/` and `metadata_snapshots/` if the data are elsewhere. `S04_RUN` selects the cache and output directory (default `runs/full/`). Use a fresh directory when inputs or settings change. CPU is the default. This is a multi-year benchmark. The uncompressed station-by-time feature array would exceed 200 GB, so preparation caches compressed blocks on disk.

## Experiment

Three consecutive valid five-minute counts form a 15-minute target. At each forecast origin, models use the observations available before that interval. December 2015 supplies history for the first training forecasts. We select stations from 2022 coverage and metadata, fit on 2016–2022, select checkpoints on 2023, and evaluate every eligible interval in 2024–2025. All models are scored on the same station–time pairs.

- [Station selection and normalization](src/full_prepare.py)
- [Geographic candidates and training-period edge weights](src/full_graph.py)
- [GNN architecture](src/s04_weekly_gnn.py) and [full-period training](src/full_train.py)
- [Ridge](src/full_ridge.py), [ARIMA, seasonal ARIMA, persistence and panel ARX](src/full_baseline_ar.py), [LSTM](src/full_baseline_lstm.py), and [histogram boosting](src/full_baseline_tree.py)

Evaluation writes `result/all_baselines/metrics.csv` under the run directory. It includes MAE, RMSE, WAPE, mean signed error, and hotspot-onset metrics. The original test run scored 76,599,135 forecasts. MAE was 26.88 vehicles per station per 15 minutes for the GNN, 27.88 for its station-only control, and 30.42 for ridge regression.

To export observed counts and all model predictions as daily CSVs in a local ZIP and verify the rows against the scores, run `sh run.sh export`. The figures in `figures/` come from the earlier sampled experiment. Its station roster and results differ from the full-period benchmark.

## Code provenance

OpenAI Codex generated and revised experiment code in `src/`, figure scripts in `figures/`, and tests in `tests/`. The full-period entry points (`src/full_*`) were adapted from those experiment scripts. Codex also prepared the shell runner and repository documentation. EvoXXLTraffic provides the source data.
