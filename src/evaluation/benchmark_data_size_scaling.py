"""
Chronological Real-Data Size Scaling Benchmark (25%, 50%, 75%, 100% of Orlando Blocks)
Separates:
1. Preprocessing ETL Scaling: Pandas/NumPy (.npy) vs. PySpark local[4] (fixed 16 partitions,
   Parquet) across chronological subsets of the real Orlando FPV CSV (25%, 50%, 75%, 100% of
   raw rows preserving chronological order).
2. Model Training Scaling: scikit-learn RF vs. Spark MLlib RF (t+1, 50 trees, depth 8,
   1/3 features, fixed 16 partitions) across chronological block subsets (first 25%, 50%, 75%,
   100% of the 165 real training blocks—never random row sampling).
Exports:
- outputs/metrics/data_size_etl_scaling.csv
- outputs/metrics/data_size_training_scaling.csv
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import DATA_DIR, METRICS_DIR, RANDOM_SEED  # noqa: E402

PYTHON_BIN = sys.executable
RAW_CSV = DATA_DIR / "raw" / "FPV_Orlando_FL_data.csv"
PARQUET_TRAIN = DATA_DIR / "processed_orlando_parquet" / "train"


def run_etl_size_fraction(frac: float) -> dict:
    """Writes first frac of raw Orlando CSV chronologically and times Pandas vs. PySpark ETL."""
    with tempfile.TemporaryDirectory(prefix=f"fpv_size_{int(frac*100)}_") as tmpdir:
        tmp = Path(tmpdir)
        sub_csv = tmp / "orlando_sub.csv"
        if frac >= 0.999:
            csv_to_use = RAW_CSV
            n_raw = 949980
        else:
            n_raw = int(949980 * frac)
            with open(RAW_CSV, "r", encoding="utf-8") as fin, open(sub_csv, "w", encoding="utf-8") as fout:
                header = fin.readline()
                fout.write(header)
                for i, line in enumerate(fin):
                    if i >= n_raw:
                        break
                    fout.write(line)
            csv_to_use = sub_csv

        # 1. Pandas ETL timing
        pd_code = f"""
import sys, time, json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import MinMaxScaler
sys.path.insert(0, {repr(str(PROJECT_ROOT))})
from src.preprocessing.fpv_orlando_loader import load_and_clean_orlando_telemetry, extract_continuous_sliding_windows

t0 = time.perf_counter()
df_c = load_and_clean_orlando_telemetry(Path({repr(str(csv_to_use))}))
X_tr, y_tr, X_te, y_te, _, _ = extract_continuous_sliding_windows(df_c)
sx, sy = MinMaxScaler(), MinMaxScaler()
X_tr = sx.fit_transform(X_tr)
X_te = sx.transform(X_te)
y_tr = sy.fit_transform(y_tr)
y_te = sy.transform(y_te)
out = Path({repr(str(tmp / "pd_out"))})
out.mkdir(exist_ok=True)
np.save(out / "X_train.npy", X_tr)
np.save(out / "X_test.npy", X_te)
dt = time.perf_counter() - t0
print("JSON:" + json.dumps({{"pandas_sec": round(dt, 3), "clean_rows": len(df_c), "windows": len(X_tr) + len(X_te)}}))
"""
        res_pd = subprocess.run([PYTHON_BIN, "-c", pd_code], capture_output=True, text=True, check=True)
        pd_info = json.loads([l for l in res_pd.stdout.splitlines() if l.startswith("JSON:")][0][5:])

        # 2. PySpark ETL timing (local[4], fixed 16 partitions)
        sp_code = f"""
import sys, json
sys.path.insert(0, {repr(str(PROJECT_ROOT))})
from src.preprocessing.pyspark_orlando_pipeline import run_pyspark_pipeline
meta = run_pyspark_pipeline(
    raw_csv_path={repr(str(csv_to_use))},
    output_parquet_path={repr(str(tmp / "sp_out"))},
    master="local[4]",
    shuffle_partitions=16,
    write_output=True,
)
print("JSON:" + json.dumps({{"pyspark_sec": meta["timings_sec"]["total_sec"]}}))
"""
        res_sp = subprocess.run([PYTHON_BIN, "-c", sp_code], capture_output=True, text=True, check=True)
        sp_info = json.loads([l for l in res_sp.stdout.splitlines() if l.startswith("JSON:")][0][5:])

        return {
            "Fraction_Pct": int(round(frac * 100)),
            "Raw_Rows": n_raw,
            "Clean_Rows": pd_info["clean_rows"],
            "Total_Windows": pd_info["windows"],
            "Pandas_ETL_Sec": pd_info["pandas_sec"],
            "PySpark_local4_ETL_Sec": sp_info["pyspark_sec"],
            "PySpark_Throughput_RawRows_Per_Sec": round(n_raw / sp_info["pyspark_sec"], 1),
        }


def run_training_size_scaling(fractions=(0.25, 0.50, 0.75, 1.0)) -> list:
    """Times scikit-learn RF vs Spark MLlib RF (t+1, 50 trees, depth 8) on chronological block fractions."""
    # Spark side runs in one JVM cleanly across block fractions (fixed 16 partitions, local[4])
    sp_code = f"""
import sys, time, json
sys.path.insert(0, {repr(str(PROJECT_ROOT))})
import pyspark.sql.functions as F
from pyspark.ml.regression import RandomForestRegressor
from src.config import RANDOM_SEED
from src.models.train_spark_mllib import get_spark_session

spark = get_spark_session(app_name="FPV_SizeScaling", master="local[4]", shuffle_partitions=16, driver_memory="8g")
df_all = spark.read.parquet({repr(str(PARQUET_TRAIN))}).select("block_id", "features", "INVPWR_lead_1").cache()
blocks = [r["block_id"] for r in df_all.select("block_id").distinct().orderBy("block_id").collect()]

out = []
for frac in {list(fractions)}:
    n_blk = int(round(len(blocks) * frac))
    cutoff = blocks[n_blk - 1]
    sub = df_all.filter(F.col("block_id") <= cutoff).repartition(16).cache()
    n_win = sub.count()
    rf = RandomForestRegressor(
        featuresCol="features", labelCol="INVPWR_lead_1",
        numTrees=50, maxDepth=8, featureSubsetStrategy="onethird",
        maxBins=32, maxMemoryInMB=64, seed=RANDOM_SEED,
    )
    t0 = time.perf_counter()
    rf.fit(sub)
    dt = time.perf_counter() - t0
    sub.unpersist()
    out.append({{"frac": frac, "n_blocks": n_blk, "n_windows": n_win, "spark_rf_sec": round(dt, 3)}})

spark.stop()
print("JSON:" + json.dumps(out))
"""
    res_sp = subprocess.run([PYTHON_BIN, "-c", sp_code], capture_output=True, text=True, check=True)
    sp_list = json.loads([l for l in res_sp.stdout.splitlines() if l.startswith("JSON:")][0][5:])

    # Matching scikit-learn RF (50 trees, depth 8, 1/3 features, n_jobs=4 to match local[4]!)
    from sklearn.ensemble import RandomForestRegressor
    import joblib
    X_tr = np.load(DATA_DIR / "processed_orlando" / "X_train.npy")
    y_tr_s = np.load(DATA_DIR / "processed_orlando" / "y_train.npy")
    scaler_y = joblib.load(PROJECT_ROOT / "outputs" / "models" / "scalers_orlando" / "scaler_y.joblib")
    y_tr_raw = scaler_y.inverse_transform(y_tr_s)[:, 0]

    rows = []
    for rec in sp_list:
        n_win = rec["n_windows"]
        t0 = time.perf_counter()
        reg = RandomForestRegressor(
            n_estimators=50,
            max_depth=8,
            max_features=1.0 / 3.0,
            random_state=RANDOM_SEED,
            n_jobs=4,
        )
        reg.fit(X_tr[:n_win], y_tr_raw[:n_win])
        sk_dt = time.perf_counter() - t0
        rows.append(
            {
                "Fraction_Pct": int(round(rec["frac"] * 100)),
                "Train_Blocks": rec["n_blocks"],
                "Train_Windows": n_win,
                "Sklearn_RF_4Cores_Sec": round(sk_dt, 3),
                "Spark_RF_local4_Sec": rec["spark_rf_sec"],
                "Spark_Throughput_Win_Per_Sec": round(n_win / rec["spark_rf_sec"], 1),
                "Sklearn_Throughput_Win_Per_Sec": round(n_win / sk_dt, 1),
            }
        )
    return rows


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 74)
    print("REAL-DATA CHRONOLOGICAL SIZE SCALING (25%, 50%, 75%, 100%)")
    print("=" * 74)

    print("\n--- Part A: Preprocessing ETL Scaling (Pandas vs. PySpark local[4], 16 parts) ---")
    etl_rows = []
    for frac in (0.25, 0.50, 0.75, 1.0):
        r = run_etl_size_fraction(frac)
        etl_rows.append(r)
        print(
            f"  {r['Fraction_Pct']:3d}% ({r['Raw_Rows']:7,} raw -> {r['Total_Windows']:6,} win) | "
            f"Pandas={r['Pandas_ETL_Sec']:5.2f}s | PySpark={r['PySpark_local4_ETL_Sec']:5.2f}s"
        )
    pd.DataFrame(etl_rows).to_csv(METRICS_DIR / "data_size_etl_scaling.csv", index=False)

    print("\n--- Part B: RF Training Scaling (4 cores, t+1, 50 trees, depth 8, 16 parts) ---")
    tr_rows = run_training_size_scaling((0.25, 0.50, 0.75, 1.0))
    for r in tr_rows:
        print(
            f"  {r['Fraction_Pct']:3d}% ({r['Train_Blocks']:3d} blocks, {r['Train_Windows']:6,} win) | "
            f"sklearn(4c)={r['Sklearn_RF_4Cores_Sec']:5.2f}s | Spark local[4]={r['Spark_RF_local4_Sec']:5.2f}s"
        )
    pd.DataFrame(tr_rows).to_csv(METRICS_DIR / "data_size_training_scaling.csv", index=False)
    print("\nSaved real-data size scaling CSVs to outputs/metrics/.")


if __name__ == "__main__":
    main()

