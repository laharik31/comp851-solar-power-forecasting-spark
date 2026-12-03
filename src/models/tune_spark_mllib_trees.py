"""
Chronological Block-Separated Hyperparameter Tuning & Refit — Apache Spark MLlib (RF 5x & GBT 5x)
Implements Week-11-aligned Spark MLlib tuning adapted to prevent temporal leakage:
- Uses pyspark.ml.tuning.ParamGridBuilder and RegressionEvaluator directly on Spark Parquet
  (data/processed_orlando_parquet/{train,test}) with ZERO NumPy/Pandas bridge.
- Avoids Spark's default random TrainValidationSplit / CrossValidator (which leaks overlapping
  120-minute windows across train and validation) by enforcing a strict chronological block split:
    * Inner-train: first 132 contiguous blocks (38,099 windows)
    * Validation:  final 33 training blocks (11,294 windows), 13.82h observation-boundary gap
    * Held-out test: 42 contiguous blocks (17,402 windows), 13.88h gap, untouched during tuning
- Fits Spark MinMaxScaler strictly on inner-train blocks during validation search.
- Holds Spark partitions fixed at 16 (and maxMemoryInMB=64) across all candidate runs.
- Checkpoints every completed candidate immediately to outputs/metrics/tuning_spark_validation.csv
  and automatically skips already-completed candidates on resume.
- Selects ONE winning configuration per model family by lowest average validation RMSE across
  all 5 horizons, refits on all 165 training blocks, evaluates on held-out test Parquet, and
  persists models, chronological test predictions, metrics CSVs, and metadata JSON.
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
from src.models.train_spark_mllib import get_spark_session  # noqa: E402

ORLANDO_CAPACITY_WATTS = 27600.0
PARQUET_DIR = DATA_DIR / "processed_orlando_parquet"
PREDS_DIR = OUTPUTS_DIR / "predictions"
VAL_CSV = METRICS_DIR / "tuning_spark_validation.csv"


def load_existing_checkpoints() -> pd.DataFrame:
    if VAL_CSV.exists():
        return pd.read_csv(VAL_CSV)
    return pd.DataFrame()


def append_checkpoint(row: dict):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df_existing = load_existing_checkpoints()
    df_new = pd.concat([df_existing, pd.DataFrame([row])], ignore_index=True)
    df_new.to_csv(VAL_CSV, index=False)


def run_spark_tuning_and_refit(
    master: str = "local[*]",
    partitions: int = 16,
    max_memory_mb: int = 64,
    families: tuple = ("gbt", "rf"),
    skip_refit: bool = False,
):
    import pyspark.sql.functions as F
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.feature import MinMaxScaler
    from pyspark.ml.regression import GBTRegressor, RandomForestRegressor
    from pyspark.ml.tuning import ParamGridBuilder

    train_parquet = PARQUET_DIR / "train"
    test_parquet = PARQUET_DIR / "test"
    if not train_parquet.exists() or not test_parquet.exists():
        raise FileNotFoundError(
            f"Parquet dataset missing at {PARQUET_DIR}. Run pyspark_orlando_pipeline.py first."
        )

    spark = get_spark_session(
        app_name="FPV_Orlando_Spark_Tuning",
        master=master,
        shuffle_partitions=partitions,
        driver_memory="8g",
    )

    print("=" * 80)
    print(f"SPARK MLLIB BLOCK-SEPARATED TUNING (Spark {spark.version}, master={master}, parts={partitions})")
    print("=" * 80)

    target_cols = [f"INVPWR_lead_{k}" for k in range(1, 6)]
    df_train_all = spark.read.parquet(str(train_parquet)).select(
        "TIMESTAMP", "block_id", "features_raw", "features", *target_cols
    )

    # Identify strict chronological 132 / 33 block boundary on Spark DataFrame
    train_blocks = [
        r["block_id"]
        for r in df_train_all.select("block_id").distinct().orderBy("block_id").collect()
    ]
    n_inner_blocks = int(len(train_blocks) * 0.8)  # 132 of 165 blocks
    val_start_block = train_blocks[n_inner_blocks]

    df_inner_raw = df_train_all.filter(F.col("block_id") < val_start_block)
    df_val_raw = df_train_all.filter(F.col("block_id") >= val_start_block)

    # Verify observation-boundary gap between inner-train and validation
    inner_max_ts = df_inner_raw.agg(F.max("TIMESTAMP")).collect()[0][0]
    val_min_ts = df_val_raw.agg(F.min("TIMESTAMP")).collect()[0][0]
    inner_val_obs_gap_h = ((val_min_ts - inner_max_ts).total_seconds() - 124 * 60) / 3600.0
    assert inner_val_obs_gap_h > 0, f"Inner-train/val overlap detected: {inner_val_obs_gap_h:.2f}h"

    # Fit MinMaxScaler strictly on 132 inner-train blocks only (zero validation leakage)
    inner_scaler = MinMaxScaler(
        inputCol="features_raw", outputCol="features_inner", min=0.0, max=1.0
    ).fit(df_inner_raw)

    df_inner = (
        inner_scaler.transform(df_inner_raw)
        .select("features_inner", *target_cols)
        .repartition(partitions)
        .cache()
    )
    df_val = (
        inner_scaler.transform(df_val_raw)
        .select("features_inner", *target_cols)
        .repartition(partitions)
        .cache()
    )
    n_inner = df_inner.count()
    n_val = df_val.count()
    print(
        f"Prepared inner-train ({n_inner:,} windows, {n_inner_blocks} blocks) & "
        f"val ({n_val:,} windows, {len(train_blocks) - n_inner_blocks} blocks) | "
        f"gap = {inner_val_obs_gap_h:.2f}h"
    )

    eval_rmse = RegressionEvaluator(predictionCol="prediction", metricName="rmse")
    eval_mae = RegressionEvaluator(predictionCol="prediction", metricName="mae")

    existing = load_existing_checkpoints()
    done_keys = set(existing["Config_Key"].tolist()) if not existing.empty else set()

    # Build grids using idiomatic PySpark ParamGridBuilder
    if "gbt" in families:
        base_gbt = GBTRegressor(
            featuresCol="features_inner",
            maxBins=32,
            maxMemoryInMB=max_memory_mb,
            seed=RANDOM_SEED,
        )
        gbt_param_maps = (
            ParamGridBuilder()
            .addGrid(base_gbt.maxDepth, [3, 5])
            .addGrid(base_gbt.maxIter, [20, 50])
            .addGrid(base_gbt.stepSize, [0.05, 0.1])
            .build()
        )
        print(f"\n--- Tuning Spark MLlib GBT 5x via ParamGridBuilder ({len(gbt_param_maps)} configs) ---")
        for pmap in gbt_param_maps:
            d = int(pmap[base_gbt.maxDepth])
            it = int(pmap[base_gbt.maxIter])
            lr = float(pmap[base_gbt.stepSize])
            cfg = {"maxDepth": d, "maxIter": it, "stepSize": lr}
            key = f"spark_gbt|depth={d}|iter={it}|lr={lr}"
            if key in done_keys:
                print(f"  [SKIP cached] {key}")
                continue
            val_maes, val_rmses, fit_times = [], [], []
            for k in range(1, 6):
                target_col = f"INVPWR_lead_{k}"
                est = GBTRegressor(
                    featuresCol="features_inner",
                    labelCol=target_col,
                    maxDepth=d,
                    maxIter=it,
                    stepSize=lr,
                    maxBins=32,
                    maxMemoryInMB=max_memory_mb,
                    seed=RANDOM_SEED,
                )
                t0 = time.perf_counter()
                model = est.fit(df_inner)
                fit_times.append(time.perf_counter() - t0)
                preds = model.transform(df_val)
                val_maes.append(float(eval_mae.evaluate(preds, {eval_mae.labelCol: target_col})))
                val_rmses.append(float(eval_rmse.evaluate(preds, {eval_rmse.labelCol: target_col})))

            row = {
                "Framework": "Apache Spark MLlib",
                "Family": "GBT 5x",
                "Config_Key": key,
                "Params_JSON": json.dumps(cfg),
                "Val_Avg_MAE_W": round(float(np.mean(val_maes)), 2),
                "Val_Avg_RMSE_W": round(float(np.mean(val_rmses)), 2),
                "Val_RMSE_t1": round(val_rmses[0], 2),
                "Val_RMSE_t2": round(val_rmses[1], 2),
                "Val_RMSE_t3": round(val_rmses[2], 2),
                "Val_RMSE_t4": round(val_rmses[3], 2),
                "Val_RMSE_t5": round(val_rmses[4], 2),
                "Val_Fit_Time_Sec": round(float(sum(fit_times)), 2),
            }
            append_checkpoint(row)
            done_keys.add(key)
            print(
                f"  {key:40s} | Val MAE={row['Val_Avg_MAE_W']:7.2f} W | "
                f"Val RMSE={row['Val_Avg_RMSE_W']:7.2f} W | Fit={row['Val_Fit_Time_Sec']:6.2f}s",
                flush=True,
            )

    if "rf" in families:
        base_rf = RandomForestRegressor(
            featuresCol="features_inner",
            featureSubsetStrategy="onethird",
            maxBins=32,
            maxMemoryInMB=max_memory_mb,
            seed=RANDOM_SEED,
        )
        rf_param_maps = (
            ParamGridBuilder()
            .addGrid(base_rf.maxDepth, [6, 10])
            .addGrid(base_rf.numTrees, [50, 100])
            .build()
        )
        print(f"\n--- Tuning Spark MLlib RF 5x via ParamGridBuilder ({len(rf_param_maps)} configs) ---")
        for pmap in rf_param_maps:
            d = int(pmap[base_rf.maxDepth])
            nt = int(pmap[base_rf.numTrees])
            cfg = {"numTrees": nt, "maxDepth": d}
            key = f"spark_rf|trees={nt}|depth={d}"
            if key in done_keys:
                print(f"  [SKIP cached] {key}")
                continue
            val_maes, val_rmses, fit_times = [], [], []
            for k in range(1, 6):
                target_col = f"INVPWR_lead_{k}"
                est = RandomForestRegressor(
                    featuresCol="features_inner",
                    labelCol=target_col,
                    numTrees=nt,
                    maxDepth=d,
                    featureSubsetStrategy="onethird",
                    maxBins=32,
                    maxMemoryInMB=max_memory_mb,
                    seed=RANDOM_SEED,
                )
                t0 = time.perf_counter()
                model = est.fit(df_inner)
                fit_times.append(time.perf_counter() - t0)
                preds = model.transform(df_val)
                val_maes.append(float(eval_mae.evaluate(preds, {eval_mae.labelCol: target_col})))
                val_rmses.append(float(eval_rmse.evaluate(preds, {eval_rmse.labelCol: target_col})))

            row = {
                "Framework": "Apache Spark MLlib",
                "Family": "RF 5x",
                "Config_Key": key,
                "Params_JSON": json.dumps(cfg),
                "Val_Avg_MAE_W": round(float(np.mean(val_maes)), 2),
                "Val_Avg_RMSE_W": round(float(np.mean(val_rmses)), 2),
                "Val_RMSE_t1": round(val_rmses[0], 2),
                "Val_RMSE_t2": round(val_rmses[1], 2),
                "Val_RMSE_t3": round(val_rmses[2], 2),
                "Val_RMSE_t4": round(val_rmses[3], 2),
                "Val_RMSE_t5": round(val_rmses[4], 2),
                "Val_Fit_Time_Sec": round(float(sum(fit_times)), 2),
            }
            append_checkpoint(row)
            done_keys.add(key)
            print(
                f"  {key:40s} | Val MAE={row['Val_Avg_MAE_W']:7.2f} W | "
                f"Val RMSE={row['Val_Avg_RMSE_W']:7.2f} W | Fit={row['Val_Fit_Time_Sec']:6.2f}s",
                flush=True,
            )

    df_inner.unpersist()
    df_val.unpersist()

    if skip_refit:
        spark.stop()
        return

    # Refit winning configuration per model family on ALL 165 training blocks and test on 42 held-out blocks
    df_val_results = pd.read_csv(VAL_CSV)
    df_train_full = (
        df_train_all.select("TIMESTAMP", "features", *target_cols)
        .repartition(partitions)
        .cache()
    )
    df_test_full = (
        spark.read.parquet(str(test_parquet))
        .select("TIMESTAMP", "features", *target_cols)
        .repartition(partitions)
        .cache()
    )
    n_train_full = df_train_full.count()
    n_test_full = df_test_full.count()

    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "spark_mllib_tuned").mkdir(parents=True, exist_ok=True)

    refit_rows = []
    per_h_rows = []
    selected_configs = {}

    print("\n" + "=" * 80)
    print(f"REFITTING VALIDATION-SELECTED SPARK MLLIB MODELS ON ALL {n_train_full:,} TRAIN WINDOWS")
    print("=" * 80)

    for family, short_tag in [("RF 5x", "rf"), ("GBT 5x", "gbt")]:
        sub = df_val_results[df_val_results["Family"] == family].sort_values(
            "Val_Avg_RMSE_W", ascending=True
        )
        if sub.empty:
            continue
        best = sub.iloc[0]
        params = json.loads(best["Params_JSON"])
        selected_configs[family] = {
            "config_key": best["Config_Key"],
            "params": params,
            "val_avg_rmse_w": float(best["Val_Avg_RMSE_W"]),
            "val_avg_mae_w": float(best["Val_Avg_MAE_W"]),
        }
        print(
            f"\nSelected Spark {family}: {params} "
            f"(Val Avg RMSE = {best['Val_Avg_RMSE_W']:.2f} W, Val Avg MAE = {best['Val_Avg_MAE_W']:.2f} W)",
            flush=True,
        )

        test_maes, test_rmses, fit_times, infer_times = [], [], [], []
        pred_cols = []
        for k in range(1, 6):
            target_col = f"INVPWR_lead_{k}"
            if short_tag == "rf":
                est = RandomForestRegressor(
                    featuresCol="features",
                    labelCol=target_col,
                    numTrees=params["numTrees"],
                    maxDepth=params["maxDepth"],
                    featureSubsetStrategy="onethird",
                    maxBins=32,
                    maxMemoryInMB=max_memory_mb,
                    seed=RANDOM_SEED,
                )
            else:
                est = GBTRegressor(
                    featuresCol="features",
                    labelCol=target_col,
                    maxDepth=params["maxDepth"],
                    maxIter=params["maxIter"],
                    stepSize=params["stepSize"],
                    maxBins=32,
                    maxMemoryInMB=max_memory_mb,
                    seed=RANDOM_SEED,
                )

            t0 = time.perf_counter()
            model = est.fit(df_train_full)
            fit_sec = time.perf_counter() - t0
            fit_times.append(fit_sec)

            t_inf0 = time.perf_counter()
            preds_df = model.transform(df_test_full).cache()
            mae_w = float(eval_mae.evaluate(preds_df, {eval_mae.labelCol: target_col}))
            rmse_w = float(eval_rmse.evaluate(preds_df, {eval_rmse.labelCol: target_col}))
            infer_times.append(time.perf_counter() - t_inf0)

            test_maes.append(mae_w)
            test_rmses.append(rmse_w)
            print(f"  Refit t+{k}: MAE={mae_w:7.2f} W | RMSE={rmse_w:7.2f} W | fit={fit_sec:6.2f}s", flush=True)

            model.write().overwrite().save(str(MODELS_DIR / "spark_mllib_tuned" / f"{short_tag}_lead_{k}"))
            ordered = [
                r["prediction"]
                for r in preds_df.select("TIMESTAMP", "prediction").orderBy("TIMESTAMP").collect()
            ]
            pred_cols.append(ordered)
            preds_df.unpersist()

            per_h_rows.append(
                {
                    "Model": f"{family} Tuned (Spark MLlib)",
                    "Framework": "Apache Spark MLlib",
                    "Horizon": f"t+{k}",
                    "MAE_W": round(mae_w, 2),
                    "RMSE_W": round(rmse_w, 2),
                }
            )

        pred_mat = np.column_stack(pred_cols).astype(np.float32)
        np.save(PREDS_DIR / f"tuned_spark_{short_tag}_preds_watts.npy", pred_mat)

        # Independent check against saved y_test_raw_watts.npy
        y_raw = np.load(DATA_DIR / "processed_orlando" / "y_test_raw_watts.npy").astype(np.float64)
        avg_mae = float(np.mean(test_maes))
        avg_rmse = float(np.mean(test_rmses))
        audit_mae = float(np.mean(np.abs(y_raw - pred_mat)))
        audit_rmse = float(np.mean(np.sqrt(np.mean((y_raw - pred_mat) ** 2, axis=0))))
        assert abs(audit_mae - avg_mae) < 0.05
        assert abs(audit_rmse - avg_rmse) < 0.05

        total_fit = float(sum(fit_times))
        display = f"{family} Tuned (Spark MLlib)"
        refit_rows.append(
            {
                "Model": display,
                "Framework": "Apache Spark MLlib",
                "Selected_Params": json.dumps(params),
                "Val_Avg_RMSE_W": float(best["Val_Avg_RMSE_W"]),
                "Test_Avg_MAE_W": round(avg_mae, 2),
                "Test_Avg_RMSE_W": round(avg_rmse, 2),
                "Test_MAE_Pct_Cap": round(avg_mae / ORLANDO_CAPACITY_WATTS * 100.0, 2),
                "Test_RMSE_Pct_Cap": round(avg_rmse / ORLANDO_CAPACITY_WATTS * 100.0, 2),
                "Test_RMSE_t1": round(test_rmses[0], 2),
                "Test_RMSE_t5": round(test_rmses[4], 2),
                "Refit_Train_Time_Sec": round(total_fit, 2),
                "Test_Infer_Sec": round(float(sum(infer_times)), 3),
            }
        )
        print(
            f"==> {display} Refit Test: MAE = {avg_mae:.2f} W | RMSE = {avg_rmse:.2f} W | "
            f"Refit Time = {total_fit:.2f}s",
            flush=True,
        )

    pd.DataFrame(refit_rows).to_csv(METRICS_DIR / "tuned_spark_test_summary.csv", index=False)
    pd.DataFrame(per_h_rows).to_csv(METRICS_DIR / "tuned_spark_per_horizon.csv", index=False)
    with open(METRICS_DIR / "tuning_spark_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "spark_version": spark.version,
                "master": master,
                "partitions": partitions,
                "maxMemoryInMB": max_memory_mb,
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
                "inner_train_blocks": n_inner_blocks,
                "val_blocks": len(train_blocks) - n_inner_blocks,
                "inner_train_windows": n_inner,
                "val_windows": n_val,
                "inner_val_obs_gap_hours": round(float(inner_val_obs_gap_h), 2),
                "selected_configs": selected_configs,
                "refit_results": refit_rows,
                "total_tuning_fit_sec": round(float(df_val_results["Val_Fit_Time_Sec"].sum()), 2),
            },
            f,
            indent=2,
        )
    df_train_full.unpersist()
    df_test_full.unpersist()
    spark.stop()
    print("\nSaved Spark MLlib tuning results, refit models, predictions, and metadata.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", default="local[*]")
    parser.add_argument("--partitions", type=int, default=16)
    parser.add_argument("--max-memory-mb", type=int, default=64)
    parser.add_argument("--families", nargs="+", choices=["gbt", "rf"], default=["gbt", "rf"])
    parser.add_argument("--skip-refit", action="store_true")
    args = parser.parse_args()
    run_spark_tuning_and_refit(
        master=args.master,
        partitions=args.partitions,
        max_memory_mb=args.max_memory_mb,
        families=tuple(args.families),
        skip_refit=args.skip_refit,
    )

