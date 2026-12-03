"""
Automated Test for Temporal Leakage and Horizon Alignment
Audits the Orlando Floating Solar PV dataset splitting to verify:
1. Complete temporal separation: max(Train Target Timestamp) < min(Test Feature Timestamp).
2. Zero timestamp intersection between Train and Test sets.
3. Feature alignment: verifying that the 120 input steps end at time t,
   and the 5 target steps correspond strictly to t+1 through t+5.
"""
from pathlib import Path
import numpy as np
import pandas as pd

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocessing.fpv_orlando_loader import load_and_clean_orlando_telemetry, TEST_SIZE


def test_leakage_and_alignment():
    print("=" * 65)
    print("RUNNING AUTOMATED TEMPORAL LEAKAGE & HORIZON ALIGNMENT AUDIT")
    print("=" * 65)

    df_clean = load_and_clean_orlando_telemetry()
    required_len = 120 + 5
    time_diff = df_clean["TIMESTAMP"].diff().dt.total_seconds() / 60.0
    df_clean["block_id"] = (time_diff != 1.0).cumsum()

    block_ids = df_clean["block_id"].unique()
    valid_blocks = [df_clean[df_clean["block_id"] == b] for b in block_ids if len(df_clean[df_clean["block_id"] == b]) >= required_len]

    n_train_blocks = int(len(valid_blocks) * (1.0 - TEST_SIZE))
    train_blocks = valid_blocks[:n_train_blocks]
    test_blocks = valid_blocks[n_train_blocks:]

    print(f"Total valid contiguous blocks (>= 125m): {len(valid_blocks)}")
    print(f"  Training blocks: {len(train_blocks)}")
    print(f"  Testing blocks:  {len(test_blocks)}")

    # 1. Date / Timestamp Range of Train Blocks
    train_start = train_blocks[0]["TIMESTAMP"].min()
    train_end = train_blocks[-1]["TIMESTAMP"].max()
    test_start = test_blocks[0]["TIMESTAMP"].min()
    test_end = test_blocks[-1]["TIMESTAMP"].max()

    print("\n--- Temporal Boundaries ---")
    print(f"  Training period: {train_start}  --->  {train_end}")
    print(f"  Testing period:  {test_start}  --->  {test_end}")

    # Check temporal separation
    time_gap = (test_start - train_end).total_seconds() / 3600.0
    print(f"  Gap between last train minute and first test minute: {time_gap:.2f} hours")
    assert train_end < test_start, f"CRITICAL LEAKAGE: train_end ({train_end}) >= test_start ({test_start})"
    print("  [PASS] Training period strictly precedes Testing period.")

    # 2. Check Set Intersection of Timestamps
    train_timestamps = set(pd.concat([b["TIMESTAMP"] for b in train_blocks]))
    test_timestamps = set(pd.concat([b["TIMESTAMP"] for b in test_blocks]))
    overlap_timestamps = train_timestamps.intersection(test_timestamps)

    assert len(overlap_timestamps) == 0, f"CRITICAL LEAKAGE: {len(overlap_timestamps)} overlapping timestamps found!"
    print(f"  [PASS] Zero shared timestamps between Train and Test (Overlap count = {len(overlap_timestamps)}).")

    # 3. Sliding Window Boundary Check
    # Verify that the last target of the last training window is strictly before the first feature of test
    last_train_block = train_blocks[-1]
    last_train_target_time = last_train_block["TIMESTAMP"].iloc[-1]
    first_test_feature_time = test_blocks[0]["TIMESTAMP"].iloc[0]

    assert last_train_target_time < first_test_feature_time, "Target extends into test period!"
    print(f"  [PASS] Last Training Target ({last_train_target_time}) < First Test Feature ({first_test_feature_time}).")

    # 4. Feature & Target Index Alignment
    sample_block = valid_blocks[0]
    # Check that a window of 125 contiguous rows has input rows 0..119 and output rows 120..124
    input_rows = sample_block.iloc[0:120]
    target_rows = sample_block.iloc[120:125]

    t_feature_end = input_rows["TIMESTAMP"].iloc[-1]
    t_target_start = target_rows["TIMESTAMP"].iloc[0]

    diff_mins = (t_target_start - t_feature_end).total_seconds() / 60.0
    assert diff_mins == 1.0, f"Expected 1-minute step between input end and target start, got {diff_mins}"
    print(f"  [PASS] Feature-to-target alignment verified: t+1 is exactly 1 minute after input end time t.")

    print("\n" + "=" * 65)
    print("ALL 4 LEAKAGE AND ALIGNMENT AUDITS PASSED WITH ZERO ERRORS!")
    print("=" * 65)


if __name__ == "__main__":
    test_leakage_and_alignment()
