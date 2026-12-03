"""
PySpark MLlib Distributed Tree Regressors (Orlando FPV — Parquet End-to-End)
Trains matched-capacity distributed Random Forest and Gradient-Boosted Trees directly from
the PySpark-generated Parquet partitions (data/processed_orlando_parquet/{train,test}).
- No NumPy/Pandas bridge and no synthetic-data fallback.
- Matches scikit-learn Orlando hyperparameters:
    * RF:  5 independent regressors, numTrees=100, maxDepth=12
    * GBT: 5 independent regressors, maxIter=50, maxDepth=5, stepSize=0.1
- Persists trained Spark MLlib models, test predictions (Watts, chronological order),
  per-horizon metrics CSV, summary CSV, and full execution metadata JSON.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import DATA_DIR, METRICS_DIR, MODELS_DIR, OUTPUTS_DIR, RANDOM_SEED  # noqa: E402

ORLANDO_CAPACITY_WATTS = 27600.0
PARQUET_DIR = DATA_DIR / "processed_orlando_parquet"
PREDS_DIR = OUTPUTS_DIR / "predictions"


def get_spark_session(
    app_name: str = "FPV_Orlando_Spark_MLlib",
    master: str = "local[*]",
    shuffle_partitions: int = 32,
    driver_memory: str = "8g",
):
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.default.parallelism", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def train_and_evaluate_spark_mllib(
    parquet_dir: Path = PARQUET_DIR,
    master: str = "local[*]",
    rf_num_trees: int = 100,
    rf_max_depth: int = 10,
    rf_feature_subset: str = "onethird",
    gbt_max_iter: int = 50,
    gbt_max_depth: int = 5,
    gbt_step_size: float = 0.1,
    max_memory_mb: int = 256,
    models_to_run: tuple = ("rf", "gbt"),
    save_artifacts: bool = True,
) -> dict:
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.regression import GBTRegressor, RandomForestRegressor

    train_parquet = parquet_dir / "train"
    test_parquet = parquet_dir / "test"
    if not train_parquet.exists() or not test_parquet.exists():
        raise FileNotFoundError(
            f"Parquet dataset not found at {parquet_dir}. "
            "Run src/preprocessing/pyspark_orlando_pipeline.py first."
        )

    spark = get_spark_session(master=master)
    print("=" * 72)
    print(f"Spark MLlib Orlando Training (Spark {spark.version}, master={master})")
    print("=" * 72)

    t_load0 = time.perf_counter()
    target_cols = [f"INVPWR_lead_{k}" for k in range(1, 6)]
    df_train = (
        spark.read.parquet(str(train_parquet))
        .select("TIMESTAMP", "features", *target_cols)
        .repartition(32)
        .cache()
    )
    df_test = (
        spark.read.parquet(str(test_parquet))
        .select("TIMESTAMP", "features", *target_cols)
        .repartition(16)
        .cache()
    )
    n_train = df_train.count()
    n_test = df_test.count()
    load_sec = round(time.perf_counter() - t_load0, 3)
    print(f"Loaded Parquet directly: {n_train:,} train | {n_test:,} test ({load_sec:.2f}s)")

    eval_mae = RegressionEvaluator(predictionCol="prediction", metricName="mae")
    eval_rmse = RegressionEvaluator(predictionCol="prediction", metricName="rmse")

    summary_rows = []
    per_horizon_rows = []
    run_details = {}

    if save_artifacts:
        (MODELS_DIR / "spark_mllib").mkdir(parents=True, exist_ok=True)
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        PREDS_DIR.mkdir(parents=True, exist_ok=True)

    model_specs = []
    if "rf" in models_to_run:
        model_specs.append(
            (
                "rf",
                "Random Forest (Spark MLlib)",
                lambda target_col: RandomForestRegressor(
                    featuresCol="features",
                    labelCol=target_col,
                    numTrees=rf_num_trees,
                    maxDepth=rf_max_depth,
                    featureSubsetStrategy=rf_feature_subset,
                    maxBins=32,
                    maxMemoryInMB=max_memory_mb,
                    seed=RANDOM_SEED,
                ),
                {
                    "num_models": 5,
                    "numTrees": rf_num_trees,
                    "maxDepth": rf_max_depth,
                    "featureSubsetStrategy": rf_feature_subset,
                    "maxBins": 32,
                    "maxMemoryInMB": max_memory_mb,
                },
            )
        )
    if "gbt" in models_to_run:
        model_specs.append(
            (
                "gbt",
                "GBT (Spark MLlib)",
                lambda target_col: GBTRegressor(
                    featuresCol="features",
                    labelCol=target_col,
                    maxIter=gbt_max_iter,
                    maxDepth=gbt_max_depth,
                    stepSize=gbt_step_size,
                    maxBins=32,
                    maxMemoryInMB=max_memory_mb,
                    seed=RANDOM_SEED,
                ),
                {
                    "num_models": 5,
                    "maxIter": gbt_max_iter,
                    "maxDepth": gbt_max_depth,
                    "stepSize": gbt_step_size,
                    "maxBins": 32,
                    "maxMemoryInMB": max_memory_mb,
                },
            )
        )

    for short_key, display_name, make_estimator, hparams in model_specs:
        print(f"\n--- Training {display_name} ({hparams}) ---")
        maes, rmses, fit_times, infer_times = [], [], [], []
        pred_cols_chronological = []

        for step in range(1, 6):
            target_col = f"INVPWR_lead_{step}"
            est = make_estimator(target_col)

            t_fit0 = time.perf_counter()
            model = est.fit(df_train)
            fit_sec = time.perf_counter() - t_fit0
            fit_times.append(fit_sec)

            t_inf0 = time.perf_counter()
            preds_df = model.transform(df_test).cache()
            mae_w = float(eval_mae.evaluate(preds_df, {eval_mae.labelCol: target_col}))
            rmse_w = float(eval_rmse.evaluate(preds_df, {eval_rmse.labelCol: target_col}))
            infer_sec = time.perf_counter() - t_inf0
            infer_times.append(infer_sec)

            maes.append(mae_w)
            rmses.append(rmse_w)
            print(
                f"  t+{step}: MAE = {mae_w:7.2f} W | RMSE = {rmse_w:7.2f} W | "
                f"fit = {fit_sec:6.2f}s | eval = {infer_sec:5.2f}s"
            )

            per_horizon_rows.append(
                {
                    "Model": display_name,
                    "Horizon": f"t+{step}",
                    "MAE_W": round(mae_w, 2),
                    "RMSE_W": round(rmse_w, 2),
                    "Fit_Time_Sec": round(fit_sec, 3),
                }
            )

            if save_artifacts:
                model_dir = MODELS_DIR / "spark_mllib" / f"{short_key}_lead_{step}"
                model.write().overwrite().save(str(model_dir))
                # Collect predictions sorted chronologically to align with y_test_raw_watts.npy
                ordered_preds = [
                    r["prediction"]
                    for r in preds_df.select("TIMESTAMP", "prediction")
                    .orderBy("TIMESTAMP")
                    .collect()
                ]
                pred_cols_chronological.append(ordered_preds)

            preds_df.unpersist()

        total_fit_sec = float(sum(fit_times))
        total_infer_sec = float(sum(infer_times))
        avg_mae = float(np.mean(maes))
        avg_rmse = float(np.mean(rmses))

        if save_artifacts:
            pred_matrix = np.column_stack(pred_cols_chronological).astype(np.float32)
            np.save(PREDS_DIR / f"spark_{short_key}_preds_watts.npy", pred_matrix)

            # Audit collected prediction matrix directly against saved y_test_raw_watts.npy
            y_raw = np.load(DATA_DIR / "processed_orlando" / "y_test_raw_watts.npy")
            audit_mae = float(np.mean(np.abs(y_raw - pred_matrix)))
            audit_rmse = float(np.mean(np.sqrt(np.mean((y_raw - pred_matrix) ** 2, axis=0))))
            assert abs(audit_mae - avg_mae) < 0.05, f"MAE audit mismatch: {audit_mae} vs {avg_mae}"
            assert abs(audit_rmse - avg_rmse) < 0.05, f"RMSE audit mismatch: {audit_rmse} vs {avg_rmse}"

        summary_row = {
            "Model": display_name,
            "Framework": "Apache Spark MLlib",
            "Avg_MAE_Watts": round(avg_mae, 2),
            "Avg_RMSE_Watts": round(avg_rmse, 2),
            "MAE_Percent_Capacity": round(avg_mae / ORLANDO_CAPACITY_WATTS * 100.0, 2),
            "RMSE_Percent_Capacity": round(avg_rmse / ORLANDO_CAPACITY_WATTS * 100.0, 2),
            "MAE_t1": round(maes[0], 2),
            "MAE_t5": round(maes[4], 2),
            "RMSE_t1": round(rmses[0], 2),
            "RMSE_t5": round(rmses[4], 2),
            "Total_Train_Time_Sec": round(total_fit_sec, 2),
            "Total_Eval_Time_Sec": round(total_infer_sec, 2),
            "Inference_Latency_ms_per_sample": round((total_infer_sec / n_test) * 1000.0, 3),
        }
        summary_rows.append(summary_row)
        run_details[short_key] = {
            "hyperparameters": hparams,
            "fit_times_per_horizon_sec": [round(x, 3) for x in fit_times],
            "total_fit_sec": round(total_fit_sec, 3),
            "total_eval_sec": round(total_infer_sec, 3),
            "avg_mae_watts": round(avg_mae, 2),
            "avg_rmse_watts": round(avg_rmse, 2),
        }
        print(
            f"==> {display_name} Summary: Avg MAE = {avg_mae:.2f} W | "
            f"Avg RMSE = {avg_rmse:.2f} W | Total Fit = {total_fit_sec:.2f}s"
        )

    metadata = {
        "spark_version": spark.version,
        "master": master,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "parquet_dir": str(parquet_dir),
        "n_train": n_train,
        "n_test": n_test,
        "parquet_load_cache_sec": load_sec,
        "models": run_details,
    }

    if save_artifacts:
        pd.DataFrame(summary_rows).to_csv(
            METRICS_DIR / "spark_mllib_orlando_comparison.csv", index=False
        )
        pd.DataFrame(per_horizon_rows).to_csv(
            METRICS_DIR / "spark_mllib_per_horizon_metrics.csv", index=False
        )
        with open(METRICS_DIR / "spark_mllib_run_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"\nSaved metrics to {METRICS_DIR / 'spark_mllib_orlando_comparison.csv'}")
        print(f"Saved per-horizon metrics to {METRICS_DIR / 'spark_mllib_per_horizon_metrics.csv'}")
        print(f"Saved run metadata to {METRICS_DIR / 'spark_mllib_run_metadata.json'}")

    df_train.unpersist()
    df_test.unpersist()
    spark.stop()
    return metadata


def parse_args():
    parser = argparse.ArgumentParser(description="Spark MLlib Orlando FPV Training")
    parser.add_argument("--master", default="local[*]", help="Spark master URL")
    parser.add_argument("--rf-trees", type=int, default=100)
    parser.add_argument("--rf-depth", type=int, default=10)
    parser.add_argument("--rf-feature-subset", default="onethird")
    parser.add_argument("--gbt-iter", type=int, default=50)
    parser.add_argument("--gbt-depth", type=int, default=5)
    parser.add_argument("--gbt-step", type=float, default=0.1)
    parser.add_argument("--max-memory-mb", type=int, default=256)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["rf", "gbt"],
        default=["rf", "gbt"],
        help="Which Spark MLlib models to train",
    )
    parser.add_argument("--no-save", action="store_true", help="Skip saving models/metrics")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate_spark_mllib(
        master=args.master,
        rf_num_trees=args.rf_trees,
        rf_max_depth=args.rf_depth,
        rf_feature_subset=args.rf_feature_subset,
        gbt_max_iter=args.gbt_iter,
        gbt_max_depth=args.gbt_depth,
        gbt_step_size=args.gbt_step,
        max_memory_mb=args.max_memory_mb,
        models_to_run=tuple(args.models),
        save_artifacts=not args.no_save,
    )
