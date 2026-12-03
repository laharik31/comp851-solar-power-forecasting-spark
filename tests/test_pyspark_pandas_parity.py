"""
Automated Parity Audit: PySpark Distributed Pipeline vs. Pandas/NumPy Baseline
Verifies that data/processed_orlando_parquet/ matches data/processed_orlando/ on:
1. Exact record counts (raw, clean daylight, valid blocks, train/test windows).
2. Strict chronological separation and zero timestamp overlap in Parquet partitions.
3. Exact numerical agreement for all 360 scaled features (train and test) and
   all 5 raw-Watt forecast targets (t+1 .. t+5), within float32/float64 tolerance.
Exports audit results to outputs/metrics/pyspark_pandas_parity_audit.json.
"""
import json
import sys
from pathlib import Path
import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import DATA_DIR, METRICS_DIR, MODELS_DIR  # noqa: E402
from src.preprocessing.pyspark_orlando_pipeline import get_spark_session  # noqa: E402


def verify_pyspark_pandas_parity() -> dict:
    parquet_dir = DATA_DIR / "processed_orlando_parquet"
    pandas_dir = DATA_DIR / "processed_orlando"
    scalers_dir = MODELS_DIR / "scalers_orlando"

    with open(parquet_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Load Pandas baseline artifacts
    X_train_pd = np.load(pandas_dir / "X_train.npy")
    y_train_pd = np.load(pandas_dir / "y_train.npy")
    X_test_pd = np.load(pandas_dir / "X_test.npy")
    y_test_raw_pd = np.load(pandas_dir / "y_test_raw_watts.npy")
    scaler_y = joblib.load(scalers_dir / "scaler_y.joblib")
    y_train_raw_pd = scaler_y.inverse_transform(y_train_pd)

    print("=" * 68)
    print("RUNNING PYSPARK vs. PANDAS NUMERICAL PARITY & LEAKAGE AUDIT")
    print("=" * 68)

    # 1. Exact count checks
    assert meta["total_raw_rows"] == 949980, f"Raw row mismatch: {meta['total_raw_rows']}"
    assert meta["null_timestamp_rows"] == 0, f"Unexpected null timestamps: {meta['null_timestamp_rows']}"
    assert meta["clean_daylight_rows"] == 108607, f"Clean row mismatch: {meta['clean_daylight_rows']}"
    assert meta["valid_blocks"] == 207, f"Block count mismatch: {meta['valid_blocks']}"
    assert meta["train_blocks"] == 165, f"Train block mismatch: {meta['train_blocks']}"
    assert meta["test_blocks"] == 42, f"Test block mismatch: {meta['test_blocks']}"
    assert meta["train_windows"] == len(X_train_pd), (
        f"Train window count mismatch: Spark={meta['train_windows']} vs Pandas={len(X_train_pd)}"
    )
    assert meta["test_windows"] == len(X_test_pd), (
        f"Test window count mismatch: Spark={meta['test_windows']} vs Pandas={len(X_test_pd)}"
    )
    print(f"[PASS] Exact counts verified: 949,980 raw -> 108,607 clean -> 207 blocks -> "
          f"{len(X_train_pd):,} train / {len(X_test_pd):,} test windows.")

    # 2. Load Spark Parquet partitions sorted chronologically by TIMESTAMP
    spark = get_spark_session(app_name="FPV_Parity_Audit", master="local[*]", shuffle_partitions=8)
    target_cols = [f"INVPWR_lead_{k}" for k in range(1, 6)]

    df_train_sp = spark.read.parquet(str(parquet_dir / "train")).orderBy("TIMESTAMP")
    df_test_sp = spark.read.parquet(str(parquet_dir / "test")).orderBy("TIMESTAMP")

    train_rows = df_train_sp.select("TIMESTAMP", "features", *target_cols).collect()
    test_rows = df_test_sp.select("TIMESTAMP", "features", *target_cols).collect()
    spark.stop()

    assert len(train_rows) == len(X_train_pd)
    assert len(test_rows) == len(X_test_pd)

    # 3. Temporal separation check on Parquet timestamps
    # Each row's TIMESTAMP is forecast origin t (inputs cover [t-119m, t], targets cover [t+1m, t+5m]).
    train_ts = [r["TIMESTAMP"] for r in train_rows]
    test_ts = [r["TIMESTAMP"] for r in test_rows]
    origin_gap_hours = (test_ts[0] - train_ts[-1]).total_seconds() / 3600.0
    # Observation-boundary gap: (first test input t-119m) - (last train target t+5m) = origin_gap - 124 min
    obs_boundary_gap_hours = ((test_ts[0] - train_ts[-1]).total_seconds() - 124 * 60) / 3600.0
    overlap = len(set(train_ts).intersection(set(test_ts)))
    assert obs_boundary_gap_hours > 0, "Observation-level temporal leakage in Parquet train/test split!"
    assert overlap == 0, f"Found {overlap} overlapping timestamps in Parquet!"
    print(
        f"[PASS] Parquet temporal separation verified: {obs_boundary_gap_hours:.2f}h observation-boundary gap "
        f"({origin_gap_hours:.2f}h forecast-origin gap), 0 overlapping timestamps."
    )

    # 4. Row-by-row numerical comparison (Spark float64 vs Pandas float32)
    X_train_sp = np.vstack([r["features"].toArray() for r in train_rows]).astype(np.float64)
    y_train_sp = np.array([[r[c] for c in target_cols] for r in train_rows], dtype=np.float64)
    X_test_sp = np.vstack([r["features"].toArray() for r in test_rows]).astype(np.float64)
    y_test_sp = np.array([[r[c] for c in target_cols] for r in test_rows], dtype=np.float64)

    max_x_train_diff = float(np.max(np.abs(X_train_sp - X_train_pd.astype(np.float64))))
    max_x_test_diff = float(np.max(np.abs(X_test_sp - X_test_pd.astype(np.float64))))
    max_y_train_diff = float(np.max(np.abs(y_train_sp - y_train_raw_pd.astype(np.float64))))
    max_y_test_diff = float(np.max(np.abs(y_test_sp - y_test_raw_pd.astype(np.float64))))

    print(f"  Max |X_train_spark - X_train_pandas| (scaled [0,1]): {max_x_train_diff:.2e}")
    print(f"  Max |X_test_spark  - X_test_pandas|  (scaled [0,1]): {max_x_test_diff:.2e}")
    print(f"  Max |y_train_spark - y_train_pandas| (Watts):        {max_y_train_diff:.4e} W")
    print(f"  Max |y_test_spark  - y_test_pandas|  (Watts):        {max_y_test_diff:.4e} W")

    assert max_x_train_diff < 1e-5, f"X_train mismatch: {max_x_train_diff}"
    assert max_x_test_diff < 1e-5, f"X_test mismatch: {max_x_test_diff}"
    assert max_y_train_diff < 1e-1, f"y_train mismatch: {max_y_train_diff}"
    assert max_y_test_diff < 1e-2, f"y_test mismatch: {max_y_test_diff}"
    print("[PASS] Numerical parity verified across all 360 features and 5 targets!")

    audit = {
        "status": "PASS",
        "spark_version": meta["spark_version"],
        "total_raw_rows": meta["total_raw_rows"],
        "null_timestamp_rows": meta["null_timestamp_rows"],
        "clean_daylight_rows": meta["clean_daylight_rows"],
        "valid_blocks": meta["valid_blocks"],
        "train_blocks": meta["train_blocks"],
        "test_blocks": meta["test_blocks"],
        "train_windows": len(X_train_pd),
        "test_windows": len(X_test_pd),
        "observation_boundary_gap_hours": round(obs_boundary_gap_hours, 2),
        "forecast_origin_gap_hours": round(origin_gap_hours, 2),
        "timestamp_overlap_count": overlap,
        "max_abs_diff_X_train_scaled": max_x_train_diff,
        "max_abs_diff_X_test_scaled": max_x_test_diff,
        "max_abs_diff_y_train_watts": max_y_train_diff,
        "max_abs_diff_y_test_watts": max_y_test_diff,
        "pyspark_preprocessing_timings_sec": meta["timings_sec"],
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = METRICS_DIR / "pyspark_pandas_parity_audit.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"Saved parity audit report to: {out_file}")
    print("=" * 68)
    return audit


if __name__ == "__main__":
    verify_pyspark_pandas_parity()

