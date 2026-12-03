"""
Bounded Spark Scalability Benchmark (Strong Scaling across Local Cores)
Measures on the real Orlando Floating PV dataset (949,980 raw rows -> 49,393 train windows):
1. Preprocessing ETL: Pandas baseline wall-clock time vs. PySpark pipeline at
   local[1], local[2], local[4], and local[8] (with stage-level timing breakdown).
2. Distributed MLlib Training: Spark MLlib Random Forest (horizon t+1, numTrees=100,
   maxDepth=10, featureSubsetStrategy='onethird') strong scaling across local[1, 2, 4, 8],
   separating Parquet load/cache time from model fit time.
Exports structured results to:
- outputs/metrics/spark_etl_scaling.csv
- outputs/metrics/spark_mllib_core_scaling.csv
- outputs/metrics/spark_scaling_metadata.json
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import DATA_DIR, METRICS_DIR  # noqa: E402

PYTHON_BIN = sys.executable


def benchmark_pandas_etl() -> dict:
    """Measures end-to-end Pandas preprocessing (load, clean, blocks, windows, scale, save)."""
    with tempfile.TemporaryDirectory(prefix="fpv_pandas_bench_") as tmpdir:
        code = f"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, {repr(str(PROJECT_ROOT))})
from src.preprocessing.fpv_orlando_loader import (
    load_and_clean_orlando_telemetry,
    extract_continuous_sliding_windows,
)
from sklearn.preprocessing import MinMaxScaler
import numpy as np

t_start = time.perf_counter()
t0 = time.perf_counter()
df_clean = load_and_clean_orlando_telemetry()
t_clean = time.perf_counter() - t0

t0 = time.perf_counter()
X_tr, y_tr, X_te, y_te, _, _ = extract_continuous_sliding_windows(df_clean)
t_win = time.perf_counter() - t0

t0 = time.perf_counter()
sx, sy = MinMaxScaler(), MinMaxScaler()
X_tr_s = sx.fit_transform(X_tr)
X_te_s = sx.transform(X_te)
y_tr_s = sy.fit_transform(y_tr)
y_te_s = sy.transform(y_te)
t_scale = time.perf_counter() - t0

t0 = time.perf_counter()
out = Path({repr(tmpdir)})
np.save(out / "X_train.npy", X_tr_s)
np.save(out / "y_train.npy", y_tr_s)
np.save(out / "X_test.npy", X_te_s)
np.save(out / "y_test.npy", y_te_s)
t_write = time.perf_counter() - t0
t_total = time.perf_counter() - t_start

print("BENCH_JSON:" + json.dumps({{
    "engine": "Pandas + NumPy",
    "cores": 1,
    "ingest_clean_sec": round(t_clean, 3),
    "blocks_window_sec": round(t_win, 3),
    "scale_sec": round(t_scale, 3),
    "write_sec": round(t_write, 3),
    "total_sec": round(t_total, 3),
}}))
"""
        res = subprocess.run([PYTHON_BIN, "-c", code], capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines():
            if line.startswith("BENCH_JSON:"):
                return json.loads(line.split("BENCH_JSON:", 1)[1])
        raise RuntimeError(f"Pandas benchmark did not emit JSON:\n{res.stdout}\n{res.stderr}")


def benchmark_pyspark_etl(cores: int, shuffle_partitions: int = 16) -> dict:
    """Runs PySpark ETL in a fresh JVM subprocess with fixed shuffle_partitions."""
    with tempfile.TemporaryDirectory(prefix=f"fpv_spark_etl_{cores}_") as tmpdir:
        code = f"""
import sys, json
sys.path.insert(0, {repr(str(PROJECT_ROOT))})
from src.preprocessing.pyspark_orlando_pipeline import run_pyspark_pipeline

meta = run_pyspark_pipeline(
    output_parquet_path={repr(tmpdir)},
    master="local[{cores}]",
    shuffle_partitions={shuffle_partitions},
    write_output=True,
)
print("BENCH_JSON:" + json.dumps({{
    "engine": "PySpark",
    "cores": {cores},
    "shuffle_partitions": {shuffle_partitions},
    "ingest_sec": meta["timings_sec"]["ingest_sec"],
    "clean_sec": meta["timings_sec"]["clean_sec"],
    "blocks_sec": meta["timings_sec"]["blocks_sec"],
    "feature_scale_sec": meta["timings_sec"]["feature_scale_sec"],
    "write_sec": meta["timings_sec"]["write_sec"],
    "total_sec": meta["timings_sec"]["total_sec"],
}}))
"""
        res = subprocess.run([PYTHON_BIN, "-c", code], capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines():
            if line.startswith("BENCH_JSON:"):
                return json.loads(line.split("BENCH_JSON:", 1)[1])
        raise RuntimeError(f"PySpark ETL benchmark failed for local[{cores}]:\n{res.stderr}")


def benchmark_mllib_rf_core_scaling(
    cores: int, num_trees: int = 50, max_depth: int = 8, partitions: int = 16
) -> dict:
    """Benchmarks Spark MLlib RF (horizon t+1) in a fresh JVM at local[cores] with fixed partitions."""
    parquet_dir = DATA_DIR / "processed_orlando_parquet"
    code = f"""
import sys, time, json
sys.path.insert(0, {repr(str(PROJECT_ROOT))})
from src.config import RANDOM_SEED
from src.models.train_spark_mllib import get_spark_session
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

spark = get_spark_session(
    app_name="FPV_CoreScaling_{cores}",
    master="local[{cores}]",
    shuffle_partitions={partitions},
    driver_memory="8g",
)
t0 = time.perf_counter()
df_train = spark.read.parquet({repr(str(parquet_dir / "train"))}).select("features", "INVPWR_lead_1").repartition({partitions}).cache()
df_test = spark.read.parquet({repr(str(parquet_dir / "test"))}).select("features", "INVPWR_lead_1").repartition({partitions}).cache()
n_train = df_train.count()
n_test = df_test.count()
load_sec = time.perf_counter() - t0

rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="INVPWR_lead_1",
    numTrees={num_trees},
    maxDepth={max_depth},
    featureSubsetStrategy="onethird",
    maxBins=32,
    maxMemoryInMB=64,
    seed=RANDOM_SEED,
)
t0 = time.perf_counter()
model = rf.fit(df_train)
fit_sec = time.perf_counter() - t0

t0 = time.perf_counter()
preds = model.transform(df_test)
mae = RegressionEvaluator(labelCol="INVPWR_lead_1", predictionCol="prediction", metricName="mae").evaluate(preds)
rmse = RegressionEvaluator(labelCol="INVPWR_lead_1", predictionCol="prediction", metricName="rmse").evaluate(preds)
eval_sec = time.perf_counter() - t0

spark.stop()
print("BENCH_JSON:" + json.dumps({{
    "cores": {cores},
    "partitions": {partitions},
    "numTrees": {num_trees},
    "maxDepth": {max_depth},
    "featureSubsetStrategy": "onethird",
    "load_cache_sec": round(load_sec, 3),
    "fit_sec": round(fit_sec, 3),
    "eval_sec": round(eval_sec, 3),
    "mae_t1_watts": round(float(mae), 2),
    "rmse_t1_watts": round(float(rmse), 2),
}}))
"""
    res = subprocess.run([PYTHON_BIN, "-c", code], capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            return json.loads(line.split("BENCH_JSON:", 1)[1])
    raise RuntimeError(f"Spark MLlib core scaling failed for local[{cores}]:\n{res.stderr}")


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    core_counts = [1, 2, 4, 8]

    print("=" * 68)
    print("PART 1: PREPROCESSING ETL BENCHMARK (Pandas/NumPy vs. PySpark local[1,2,4,8], fixed 16 partitions)")
    print("=" * 68)
    pandas_rec = benchmark_pandas_etl()
    print(f"  Pandas + NumPy (single process, .npy): total = {pandas_rec['total_sec']:.2f}s")

    etl_rows = [
        {
            "Engine": "Pandas + NumPy (single process)",
            "Cores": 1,
            "Partitions": 1,
            "Output_Format": "NumPy (.npy)",
            "Total_Sec": pandas_rec["total_sec"],
            "Ingest_Clean_Sec": pandas_rec["ingest_clean_sec"],
            "Feature_Scale_Sec": round(pandas_rec["blocks_window_sec"] + pandas_rec["scale_sec"], 3),
            "Write_Sec": pandas_rec["write_sec"],
            "Speedup_vs_1Core": 1.0,
        }
    ]
    pyspark_1core_total = None
    for c in core_counts:
        rec = benchmark_pyspark_etl(c, shuffle_partitions=16)
        if c == 1:
            pyspark_1core_total = rec["total_sec"]
        speedup = round(pyspark_1core_total / rec["total_sec"], 2)
        print(f"  PySpark local[{c}] (16 parts): total = {rec['total_sec']:.2f}s (speedup vs local[1] = {speedup:.2f}x)")
        etl_rows.append(
            {
                "Engine": f"PySpark local[{c}]",
                "Cores": c,
                "Partitions": 16,
                "Output_Format": "Parquet + Vector",
                "Total_Sec": rec["total_sec"],
                "Ingest_Clean_Sec": round(rec["ingest_sec"] + rec["clean_sec"], 3),
                "Feature_Scale_Sec": round(rec["blocks_sec"] + rec["feature_scale_sec"], 3),
                "Write_Sec": rec["write_sec"],
                "Speedup_vs_1Core": speedup,
            }
        )

    df_etl = pd.DataFrame(etl_rows)
    df_etl.to_csv(METRICS_DIR / "spark_etl_scaling.csv", index=False)

    print("\n" + "=" * 68)
    print("PART 2: SPARK MLLIB RF STRONG SCALING (t+1, 50 trees, depth 8, fixed 16 partitions)")
    print("=" * 68)
    mllib_rows = []
    fit_1core = None
    for c in core_counts:
        rec = benchmark_mllib_rf_core_scaling(c, num_trees=50, max_depth=8, partitions=16)
        if c == 1:
            fit_1core = rec["fit_sec"]
        rec["speedup_vs_1core"] = round(fit_1core / rec["fit_sec"], 2)
        rec["parallel_efficiency_pct"] = round((rec["speedup_vs_1core"] / c) * 100.0, 1)
        print(
            f"  local[{c}]: fit = {rec['fit_sec']:.2f}s | load = {rec['load_cache_sec']:.2f}s | "
            f"speedup = {rec['speedup_vs_1core']:.2f}x ({rec['parallel_efficiency_pct']}% eff) | "
            f"RMSE_t1 = {rec['rmse_t1_watts']} W"
        )
        mllib_rows.append(rec)

    df_mllib = pd.DataFrame(mllib_rows)
    df_mllib.to_csv(METRICS_DIR / "spark_mllib_core_scaling.csv", index=False)

    with open(METRICS_DIR / "spark_scaling_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
                "pandas_etl": pandas_rec,
                "etl_scaling": etl_rows,
                "mllib_core_scaling": mllib_rows,
            },
            f,
            indent=2,
        )
    print("\nSaved scaling CSVs and metadata to outputs/metrics/.")


if __name__ == "__main__":
    main()
