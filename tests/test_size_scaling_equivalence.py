"""
Subset Equivalence Audit for Chronological Data-Size Scaling (25%, 50%, 75%, 100%)
Verifies that the first 41, 82, 124, and 165 chronological Spark Parquet training blocks
contain the exact same forecasting windows (features and t+1 targets) as the corresponding
prefix slices X_train[:n_win] and y_train_raw[:n_win] used by scikit-learn in
src/evaluation/benchmark_data_size_scaling.py.
Also computes exact date range and mean/std of INVPWR in validation vs. test blocks.
"""
import json
import sys
from pathlib import Path
import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import DATA_DIR, METRICS_DIR, MODELS_DIR  # noqa: E402
from src.models.train_spark_mllib import get_spark_session  # noqa: E402


def main():
    import pyspark.sql.functions as F

    X_train_pd = np.load(DATA_DIR / "processed_orlando" / "X_train.npy").astype(np.float64)
    y_train_s = np.load(DATA_DIR / "processed_orlando" / "y_train.npy")
    scaler_y = joblib.load(MODELS_DIR / "scalers_orlando" / "scaler_y.joblib")
    y_train_raw_pd = scaler_y.inverse_transform(y_train_s)[:, 0].astype(np.float64)
    y_test_raw_pd = np.load(DATA_DIR / "processed_orlando" / "y_test_raw_watts.npy")[:, 0].astype(np.float64)

    spark = get_spark_session(app_name="FPV_Subset_Equiv", master="local[*]", shuffle_partitions=8)
    df_all = (
        spark.read.parquet(str(DATA_DIR / "processed_orlando_parquet" / "train"))
        .select("TIMESTAMP", "block_id", "features", "INVPWR_lead_1")
        .orderBy("TIMESTAMP")
        .cache()
    )
    blocks = [r["block_id"] for r in df_all.select("block_id").distinct().orderBy("block_id").collect()]

    # Verify all 4 fractions used in benchmark_data_size_scaling.py
    subset_results = []
    for frac in (0.25, 0.50, 0.75, 1.0):
        n_blk = int(round(len(blocks) * frac))
        cutoff = blocks[n_blk - 1]
        rows = (
            df_all.filter(F.col("block_id") <= cutoff)
            .orderBy("TIMESTAMP")
            .select("features", "INVPWR_lead_1")
            .collect()
        )
        n_win = len(rows)
        X_sp = np.vstack([r["features"].toArray() for r in rows]).astype(np.float64)
        y_sp = np.array([r["INVPWR_lead_1"] for r in rows], dtype=np.float64)

        max_dx = float(np.max(np.abs(X_sp - X_train_pd[:n_win])))
        max_dy = float(np.max(np.abs(y_sp - y_train_raw_pd[:n_win])))
        assert max_dx < 1e-5, f"Feature mismatch at {frac}: {max_dx}"
        assert max_dy < 1e-1, f"Target mismatch at {frac}: {max_dy}"
        subset_results.append(
            {
                "fraction_pct": int(round(frac * 100)),
                "n_blocks": n_blk,
                "n_windows": n_win,
                "max_abs_diff_X": max_dx,
                "max_abs_diff_y_t1_W": max_dy,
            }
        )
        print(
            f"[PASS] {int(round(frac*100)):3d}% ({n_blk:3d} blocks, {n_win:6,} windows): "
            f"max|dX|={max_dx:.2e}, max|dy_t1|={max_dy:.4e} W"
        )

    # Exact date range and power statistics for the 33 validation blocks vs. 42 test blocks
    val_start_blk = blocks[int(len(blocks) * 0.8)]
    val_stats_row = (
        df_all.filter(F.col("block_id") >= val_start_blk)
        .agg(
            F.min("TIMESTAMP").alias("min_ts"),
            F.max("TIMESTAMP").alias("max_ts"),
            F.mean("INVPWR_lead_1").alias("mean_pwr"),
            F.stddev("INVPWR_lead_1").alias("std_pwr"),
        )
        .collect()[0]
    )
    spark.stop()

    summary = {
        "status": "PASS",
        "subset_equivalence": subset_results,
        "validation_block_stats": {
            "min_ts": str(val_stats_row["min_ts"]),
            "max_ts": str(val_stats_row["max_ts"]),
            "mean_invpwr_t1_W": round(float(val_stats_row["mean_pwr"]), 2),
            "std_invpwr_t1_W": round(float(val_stats_row["std_pwr"]), 2),
        },
        "test_block_stats": {
            "mean_invpwr_t1_W": round(float(np.mean(y_test_raw_pd)), 2),
            "std_invpwr_t1_W": round(float(np.std(y_test_raw_pd, ddof=1)), 2),
        },
    }
    print(
        f"Validation (33 blocks, {summary['validation_block_stats']['min_ts'][:10]} to "
        f"{summary['validation_block_stats']['max_ts'][:10]}): "
        f"mean={summary['validation_block_stats']['mean_invpwr_t1_W']} W, "
        f"std={summary['validation_block_stats']['std_invpwr_t1_W']} W"
    )
    print(
        f"Test (42 blocks): mean={summary['test_block_stats']['mean_invpwr_t1_W']} W, "
        f"std={summary['test_block_stats']['std_invpwr_t1_W']} W"
    )

    out_path = METRICS_DIR / "size_scaling_equivalence_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved audit to {out_path}")


if __name__ == "__main__":
    main()

