"""
PySpark Distributed Preprocessing & Lag Feature Pipeline
Implements the distributed big data pipeline for Orlando Floating Solar PV (FPV):
1. Ingests 543 MB raw CSV via Spark DataFrame
2. Enforces schema, parses Julian timestamps (yyyyDDD HH:mm:ss) in UTC, and filters sentinels
3. Identifies contiguous 1-minute daylight blocks partitioned by DAY (avoiding global single-partition shuffle)
4. Filters blocks >= 125 contiguous minutes and constructs 120 lags (360 features) + 5 lead targets
   in a single Catalyst projection (avoiding chained .withColumn() plan explosion)
5. Performs chronological block-level 80/20 split with zero temporal overlap
6. Assembles feature vectors via VectorAssembler, fits train-only MinMaxScaler, and saves Parquet + metadata
"""
import argparse
import json
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path and JAVA_HOME is configured via src.config
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import DATA_DIR, INPUT_STEPS, OUTPUT_STEPS, TEST_SIZE  # noqa: E402


def get_spark_session(
    app_name: str = "FPV_Orlando_PySpark_Pipeline",
    master: str = "local[*]",
    shuffle_partitions: int = 16,
    driver_memory: str = "8g",
):
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.default.parallelism", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def run_pyspark_pipeline(
    raw_csv_path: str = str(DATA_DIR / "raw" / "FPV_Orlando_FL_data.csv"),
    output_parquet_path: str = str(DATA_DIR / "processed_orlando_parquet"),
    master: str = "local[*]",
    shuffle_partitions: int = 16,
    write_output: bool = True,
) -> dict:
    import pyspark.sql.functions as F
    from pyspark.ml.feature import MinMaxScaler, VectorAssembler
    from pyspark.sql.types import DoubleType
    from pyspark.sql.window import Window

    spark = get_spark_session(master=master, shuffle_partitions=shuffle_partitions)
    print("=" * 68)
    print(f"PySpark Distributed Preprocessing Pipeline (Spark {spark.version}, master={master})")
    print("=" * 68)

    timings = {}
    t_start = time.perf_counter()

    # Step 1: Distributed Ingestion
    t0 = time.perf_counter()
    print(f"[1/6] Reading raw CSV: {raw_csv_path}")
    df_raw = spark.read.csv(raw_csv_path, header=True, inferSchema=False)
    total_raw_rows = df_raw.count()
    timings["ingest_sec"] = round(time.perf_counter() - t0, 3)
    print(f"      Total raw observations: {total_raw_rows:,} ({timings['ingest_sec']:.2f}s)")

    # Step 2: Casting, Sentinel Filtering, and UTC Julian Timestamp Parsing
    t0 = time.perf_counter()
    print("[2/6] Parsing Julian timestamps (yyyyDDD HH:mm:ss, UTC) and filtering sentinels...")
    df = df_raw.select(
        F.trim(F.col("DAY")).alias("DAY"),
        F.trim(F.col("HOUR")).alias("HOUR"),
        *[
            F.when(F.col(c).cast(DoubleType()) >= 32765.0, F.lit(None).cast(DoubleType()))
            .otherwise(F.col(c).cast(DoubleType()))
            .alias(c)
            for c in ["POAIR1", "SEPTMA", "INVPWR"]
        ],
    ).withColumn(
        "TIMESTAMP",
        F.to_timestamp(F.concat_ws(" ", F.col("DAY"), F.col("HOUR")), "yyyyDDD HH:mm:ss"),
    )

    null_ts_count = df.filter(F.col("TIMESTAMP").isNull()).count()
    df_clean = df.filter(
        F.col("TIMESTAMP").isNotNull()
        & F.col("POAIR1").isNotNull()
        & F.col("SEPTMA").isNotNull()
        & F.col("INVPWR").isNotNull()
        & (F.col("POAIR1") > 10.0)
        & (F.col("INVPWR") >= 0.0)
    ).cache()

    clean_count = df_clean.count()
    timings["clean_sec"] = round(time.perf_counter() - t0, 3)
    print(
        f"      Timestamp parse nulls: {null_ts_count:,} | "
        f"Clean daylight records: {clean_count:,} ({timings['clean_sec']:.2f}s)"
    )

    # Step 3: Distributed Contiguous Block Identification Partitioned by DAY
    # Daylight observations in Orlando (POAIR1 > 10 W/m^2) span 05:xx–19:xx and never cross midnight,
    # so partitioning by DAY is exact while avoiding a single-partition global Window.orderBy().
    t0 = time.perf_counter()
    print("[3/6] Identifying contiguous 1-minute blocks (partitioned by DAY)...")
    required_len = INPUT_STEPS + OUTPUT_STEPS
    day_window = Window.partitionBy("DAY").orderBy("TIMESTAMP")

    df_blocks = (
        df_clean
        .withColumn("prev_time", F.lag("TIMESTAMP", 1).over(day_window))
        .withColumn(
            "gap_flag",
            F.when(
                F.col("prev_time").isNull()
                | ((F.unix_timestamp("TIMESTAMP") - F.unix_timestamp("prev_time")) != 60),
                F.lit(1),
            ).otherwise(F.lit(0)),
        )
        .withColumn("day_block_seq", F.sum("gap_flag").over(day_window))
        .withColumn("block_id", F.col("DAY").cast("long") * F.lit(10000) + F.col("day_block_seq"))
    )

    # Filter early to contiguous blocks with >= 125 consecutive 1-minute observations
    block_counts = df_blocks.groupBy("block_id").agg(F.count("*").alias("block_len"))
    valid_block_df = block_counts.filter(F.col("block_len") >= required_len)
    df_valid = df_blocks.join(F.broadcast(valid_block_df.select("block_id")), on="block_id", how="inner")

    distinct_blocks = [
        r["block_id"]
        for r in valid_block_df.select("block_id").orderBy("block_id").collect()
    ]
    n_valid_blocks = len(distinct_blocks)
    n_train_blocks = int(n_valid_blocks * (1.0 - TEST_SIZE))
    split_block_id = distinct_blocks[n_train_blocks]
    timings["blocks_sec"] = round(time.perf_counter() - t0, 3)
    print(
        f"      Valid contiguous blocks (>={required_len}m): {n_valid_blocks} "
        f"(Train: {n_train_blocks}, Test: {n_valid_blocks - n_train_blocks}, "
        f"split_block_id={split_block_id}) ({timings['blocks_sec']:.2f}s)"
    )

    # Step 4: Single-Projection Lag (120) & Lead (5) Feature Engineering
    # Feature order matches Pandas fpv_orlando_loader.py exactly:
    #   lag_120 (t-119) down to lag_1 (t) across [POAIR1, SEPTMA, INVPWR].
    t0 = time.perf_counter()
    print("[4/6] Generating 360 lag features + 5 lead targets via single projection...")
    block_window = Window.partitionBy("block_id").orderBy("TIMESTAMP")
    channels = ["POAIR1", "SEPTMA", "INVPWR"]

    select_exprs = [F.col("TIMESTAMP"), F.col("block_id")]
    feature_cols = []
    for step in range(INPUT_STEPS, 0, -1):
        lag_offset = step - 1  # step=120 -> lag 119 (t-119); step=1 -> lag 0 (time t)
        for ch in channels:
            col_name = f"{ch}_lag_{step}"
            if lag_offset == 0:
                select_exprs.append(F.col(ch).alias(col_name))
            else:
                select_exprs.append(F.lag(ch, lag_offset).over(block_window).alias(col_name))
            feature_cols.append(col_name)

    target_cols = []
    for lead_step in range(1, OUTPUT_STEPS + 1):
        col_name = f"INVPWR_lead_{lead_step}"
        select_exprs.append(F.lead("INVPWR", lead_step).over(block_window).alias(col_name))
        target_cols.append(col_name)

    # Keep only rows that have all 120 inputs (row_idx >= 119) and all 5 targets (row_idx <= len - 6)
    select_exprs.append(F.row_number().over(block_window).alias("_row_num"))
    select_exprs.append(F.count("*").over(Window.partitionBy("block_id")).alias("_blk_len"))

    df_featured = (
        df_valid.select(*select_exprs)
        .filter(
            (F.col("_row_num") >= INPUT_STEPS)
            & (F.col("_row_num") <= F.col("_blk_len") - OUTPUT_STEPS)
        )
        .drop("_row_num", "_blk_len")
    )

    # Step 5: Assemble Feature Vectors & Fit Train-Only MinMaxScaler
    print("[5/6] Assembling feature vectors and fitting train-only MinMaxScaler...")
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    df_assembled = assembler.transform(df_featured).select(
        "TIMESTAMP", "block_id", "features_raw", *target_cols
    )

    df_train_raw = df_assembled.filter(F.col("block_id") < split_block_id).cache()
    df_test_raw = df_assembled.filter(F.col("block_id") >= split_block_id).cache()

    train_count = df_train_raw.count()
    test_count = df_test_raw.count()

    scaler = MinMaxScaler(inputCol="features_raw", outputCol="features", min=0.0, max=1.0)
    scaler_model = scaler.fit(df_train_raw)
    df_train_final = scaler_model.transform(df_train_raw)
    df_test_final = scaler_model.transform(df_test_raw)

    # Temporal boundary audit directly on Spark DataFrames
    train_bounds = df_train_final.agg(
        F.min("TIMESTAMP").alias("min_ts"), F.max("TIMESTAMP").alias("max_ts")
    ).collect()[0]
    test_bounds = df_test_final.agg(
        F.min("TIMESTAMP").alias("min_ts"), F.max("TIMESTAMP").alias("max_ts")
    ).collect()[0]
    assert train_bounds["max_ts"] < test_bounds["min_ts"], "Temporal overlap detected in Spark split!"
    timings["feature_scale_sec"] = round(time.perf_counter() - t0, 3)
    print(
        f"      Train windows: {train_count:,} ({train_bounds['min_ts']} -> {train_bounds['max_ts']})"
    )
    print(
        f"      Test windows:  {test_count:,} ({test_bounds['min_ts']} -> {test_bounds['max_ts']})"
    )
    print(f"      Feature engineering + scaling completed in {timings['feature_scale_sec']:.2f}s")

    # Step 6: Save Distributed Parquet Partitions + Metadata
    t0 = time.perf_counter()
    out_path = Path(output_parquet_path)
    if write_output:
        out_path.mkdir(parents=True, exist_ok=True)
        train_path = str(out_path / "train")
        test_path = str(out_path / "test")
        scaler_path = str(out_path / "feature_scaler_model")

        print(f"[6/6] Writing Parquet partitions to: {out_path}")
        df_train_final.write.mode("overwrite").parquet(train_path)
        df_test_final.write.mode("overwrite").parquet(test_path)
        scaler_model.write().overwrite().save(scaler_path)
    timings["write_sec"] = round(time.perf_counter() - t0, 3)
    timings["total_sec"] = round(time.perf_counter() - t_start, 3)

    metadata = {
        "spark_version": spark.version,
        "master": master,
        "shuffle_partitions": shuffle_partitions,
        "raw_csv_path": str(raw_csv_path),
        "total_raw_rows": total_raw_rows,
        "null_timestamp_rows": null_ts_count,
        "clean_daylight_rows": clean_count,
        "valid_blocks": n_valid_blocks,
        "train_blocks": n_train_blocks,
        "test_blocks": n_valid_blocks - n_train_blocks,
        "split_block_id": int(split_block_id),
        "train_windows": train_count,
        "test_windows": test_count,
        "num_features": len(feature_cols),
        "num_targets": len(target_cols),
        "feature_cols": feature_cols,
        "target_cols": target_cols,
        "train_ts_min": str(train_bounds["min_ts"]),
        "train_ts_max": str(train_bounds["max_ts"]),
        "test_ts_min": str(test_bounds["min_ts"]),
        "test_ts_max": str(test_bounds["max_ts"]),
        "timings_sec": timings,
    }

    if write_output:
        with open(out_path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    print("=" * 68)
    print(f"PySpark Pipeline finished in {timings['total_sec']:.2f}s (write_output={write_output})")
    print("=" * 68)

    df_clean.unpersist()
    df_train_raw.unpersist()
    df_test_raw.unpersist()
    spark.stop()
    return metadata


def parse_args():
    parser = argparse.ArgumentParser(description="Orlando FPV PySpark Preprocessing Pipeline")
    parser.add_argument(
        "--raw-csv",
        default=str(DATA_DIR / "raw" / "FPV_Orlando_FL_data.csv"),
        help="Path to raw Orlando FPV CSV",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DATA_DIR / "processed_orlando_parquet"),
        help="Directory for output Parquet partitions and metadata",
    )
    parser.add_argument(
        "--master",
        default="local[*]",
        help="Spark master URL (e.g., local[1], local[2], local[4], local[8], local[*])",
    )
    parser.add_argument(
        "--shuffle-partitions",
        type=int,
        default=16,
        help="spark.sql.shuffle.partitions and default parallelism",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Skip writing Parquet output (useful for dry-run timing)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pyspark_pipeline(
        raw_csv_path=args.raw_csv,
        output_parquet_path=args.output_dir,
        master=args.master,
        shuffle_partitions=args.shuffle_partitions,
        write_output=not args.no_write,
    )
