# Reproducible Solar Power Forecasting with Apache Spark, Tree Ensembles, and Deep Sequence Models

**Course:** COMP 851 — Big Data Analytics (Fall 2026)  
**Author:** Sri Lahari Kari, Department of Computational Data Science and Engineering, North Carolina A&T State University  

## Overview

This repository implements and audits a reproducible five-minute-ahead (`t+1` to `t+5`) photovoltaic (PV) power forecasting pipeline from 120 minutes of lagged irradiance (`POAIR1`), module temperature (`SEPTMA`), and inverter active power (`INVPWR`) telemetry. Using 949,980 one-minute observations (543 MB) from the public Orlando, Florida Floating PV dataset (FSEC/NREL OEDI submission 6179), the project evaluates:

1. **Dual parity-verified preprocessing pipelines:** Single-process Pandas/NumPy (`.npy`) vs. distributed PySpark (`Parquet` + `VectorAssembler` + train-only `MinMaxScaler`, day-partitioned contiguous blocks, single-projection lag/lead generation).
2. **Strict chronological train / validation / test hyperparameter tuning (`132 / 33 / 42` contiguous blocks):**
   - `38,099` inner-train windows (`132` blocks) → `11,294` validation windows (`33` blocks, `13.82 h` observation-boundary gap, inner-train-only scaling) → `17,402` held-out test windows (`42` blocks, `13.88 h` gap).
   - Identical 12-configuration grids (4 RF + 8 GBT/HistGBT) for Spark MLlib (via `ParamGridBuilder` directly on Parquet) and scikit-learn, refitting validation winners on all 165 training blocks.
   - Block-validated PyTorch architectural replications of Andrade et al. (2023) (`MLP`, `SimpleRNN`, `LSTM`).
3. **Controlled Spark scalability benchmarks:**
   - **Core scaling:** Fixed 16 partitions across `local[1, 2, 4, 8]` for ETL ($2.24\times$) and MLlib RF ($2.65\times$).
   - **Chronological real-data size scaling:** `25%, 50%, 75%, 100%` of real Orlando blocks at matched 4 cores (`local[4]` vs. `n_jobs=4`), separating ETL scaling and RF training scaling.

> **Note on data provenance:** The original Brazilian dataset from Andrade et al. (2023) was unavailable; therefore, neural-network experiments represent an architectural and protocol replication on the real Orlando Floating PV dataset. Earlier synthetic mock scripts (`src/data_generation/generate_mock_dat.py`, `data/sample/`, `data/processed/`, `src/models/train_trees.py`) were used only as initial development fixtures and are excluded from all reported experiments.

---

## Verified Environment

- **Hardware:** 10-core Apple Silicon workstation, 16 GB RAM (macOS)
- **Runtime:** Python 3.14 (Anaconda), OpenJDK 17 (`/opt/homebrew/opt/openjdk@17`, auto-configured via `src/config.py`)
- **Key Packages:** `pyspark==4.2.0`, `pyarrow==23.0.1`, `scikit-learn==1.9.0`, `torch==2.15.0` (MPS), `numpy==2.4.6`, `pandas==3.0.3`, `matplotlib==3.11.0`, `joblib==1.5.3`

---

## End-to-End Reproduction Commands

> **Raw data download (excluded from Git due to 543 MB size):** Download `FPV_Orlando_FL_data.csv` from the DOE/NREL Open Energy Data Initiative ([OEDI submission 6179](https://data.openei.org/submissions/6179)) and place it at `data/raw/FPV_Orlando_FL_data.csv`. *(Note: `data/processed_orlando/y_test_raw_watts.npy`, all 14 aligned prediction arrays in `outputs/predictions/`, and all audited CSV/JSON summaries in `outputs/metrics/` are included in this repository so Steps 8–9 can be audited immediately without downloading the raw CSV.)*

Run all commands from the repository root:

```bash
# 1. Single-process Pandas/NumPy reference preprocessing + leakage audit
python3 src/preprocessing/fpv_orlando_loader.py
python3 tests/test_leakage_and_alignment.py

# 2. Refactored PySpark distributed preprocessing (Parquet + VectorAssembler + train-only MinMaxScaler)
python3 src/preprocessing/pyspark_orlando_pipeline.py

# 3. Automated PySpark-vs-Pandas numerical parity & temporal separation audit
python3 tests/test_pyspark_pandas_parity.py

# 4. Exploratory single-node & Spark baselines (retained for transparency)
python3 src/models/train_orlando_trees.py
python3 src/models/train_spark_mllib.py --rf-trees 100 --rf-depth 10 --rf-feature-subset onethird --max-memory-mb 64

# 5. Chronological 132/33/42 block-separated hyperparameter tuning & 165-block refit
python3 src/models/tune_sklearn_trees.py
python3 src/models/tune_spark_mllib_trees.py --master "local[*]" --partitions 16 --max-memory-mb 64

# 6. Block-separated PyTorch neural baselines (MLP, SimpleRNN, LSTM; 132/33 block split)
python3 src/models/train_orlando_neural.py --device auto

# 7. Controlled Spark scalability benchmarks (fixed-16-partition core scaling + 25%-100% data-size scaling)
python3 src/evaluation/benchmark_spark_scaling.py
python3 src/evaluation/benchmark_data_size_scaling.py
python3 tests/test_size_scaling_equivalence.py

# 8. Independent prediction audit across all 11 saved prediction matrices + regime breakdown
python3 src/evaluation/audit_all_models.py

# 9. Generate all 5 publication IEEE figures directly from audited CSVs
python3 src/evaluation/generate_final_figures.py
```

---

## Summary of Audited Results (17,402 Held-Out Test Windows)

| Model | Protocol | Framework | Avg MAE (W) | Avg RMSE (W) | Train/Refit (s)* |
|---|---|---|---:|---:|---:|
| Persistence | Reference | Reference | **1,016.41** | 2,117.66 | — |
| RF 5× Tuned (`100t, d=10`) | Val-Selected | scikit-learn (CPU) | 1,093.07 | **1,947.82** | 116.61 |
| RF 5× Tuned (`100t, d=10, 16p`) | Val-Selected | Spark MLlib (Parquet) | 1,110.32 | 1,959.60 | 524.28 |
| HistGBT 5× Tuned (`50i, d=5, lr=0.1`) | Val-Selected | scikit-learn (CPU) | 1,100.02 | 1,950.29 | **8.13** |
| GBT 5× Tuned (`50i, d=3, lr=0.1, 16p`) | Val-Selected | Spark MLlib (Parquet) | 1,216.16 | 2,049.32 | 58.71 |
| RF Multi-Output (`1x100t, d=12`) | Exploratory | scikit-learn (CPU) | 1,071.97 | 1,958.94 | 84.52 |
| GBT Exact (`5x50i, d=5`) | Exploratory | scikit-learn (CPU) | 1,106.02 | 1,951.86 | 1,221.46 |
| GBT (`5x50i, d=5, 32p`) | Exploratory | Spark MLlib (Parquet) | 1,162.37 | 2,038.97 | 150.69 |
| MLP (120 units) | Block-Val | PyTorch (MPS) | 1,324.05 | 2,062.05 | 13.89 |
| SimpleRNN (120 units) | Block-Val | PyTorch (MPS) | 1,201.85 | 2,029.75 | 98.33 |
| LSTM (120 units) | Block-Val | PyTorch (MPS) | 1,171.09 | 2,034.69 | 310.35 |

*\*Single-run measured durations across CPU and Apple Silicon MPS backends; not hardware-normalized.*
