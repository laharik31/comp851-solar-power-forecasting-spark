"""
Orlando Floating Solar PV (FPV) Real-Data Ingestion & Sequence Pipeline
Processes the high-resolution 1-minute telemetry from the Florida Solar Energy Center / US DOE:
- File: data/raw/FPV_Orlando_FL_data.csv
- Variables:
  * POAIR1: Plane of Array Solar Irradiance (W/m^2)
  * SEPTMA: Southeast PV Module Temperature (deg C)
  * INVPWR: Inverter AC Power Output (Watts)
- Handles 32767/32766 Modbus sentinels (night/comm timeout)
- Reconstructs contiguous 1-minute daylight sequences (>= 125 minutes)
- Generates 120 historical lags (360 features) and 5 direct future targets (t+1 to t+5)
"""
from pathlib import Path
from typing import Tuple, Dict
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import DATA_DIR, MODELS_DIR, TEST_SIZE

FPV_RAW_CSV = DATA_DIR / "raw" / "FPV_Orlando_FL_data.csv"
FPV_PROCESSED_DIR = DATA_DIR / "processed_orlando"


def load_and_clean_orlando_telemetry(csv_path: Path = FPV_RAW_CSV) -> pd.DataFrame:
    """Reads raw Orlando CSV, parses Julian timestamps, and filters sentinels."""
    print(f"Loading raw Orlando FPV telemetry from: {csv_path}")
    cols = ["DAY", "HOUR", "POAIR1", "SEPTMA", "INVPWR"]
    df = pd.read_csv(csv_path, usecols=cols)

    # Convert numeric fields
    for col in ["POAIR1", "SEPTMA", "INVPWR"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Filter out 32766 and 32767 sentinels
    for col in ["POAIR1", "SEPTMA", "INVPWR"]:
        df.loc[df[col] >= 32765, col] = np.nan

    # Parse Julian Day and Hour into proper datetime (format: %Y%j %H:%M:%S)
    print("Parsing Julian timestamps...")
    df["TIMESTAMP"] = pd.to_datetime(
        df["DAY"].astype(str) + " " + df["HOUR"], format="%Y%j %H:%M:%S", errors="coerce"
    )
    df = df.dropna(subset=["TIMESTAMP"]).sort_values("TIMESTAMP").reset_index(drop=True)

    # Filter daylight observations: Irradiance > 10 W/m^2 and valid power >= 0
    clean_daylight = df.dropna(subset=["POAIR1", "SEPTMA", "INVPWR"]).copy()
    clean_daylight = clean_daylight[
        (clean_daylight["POAIR1"] > 10.0) & (clean_daylight["INVPWR"] >= 0.0)
    ].reset_index(drop=True)

    print(f"Cleaned daylight records extracted: {len(clean_daylight):,} observations.")
    return clean_daylight


def extract_continuous_sliding_windows(
    df: pd.DataFrame, input_steps: int = 120, output_steps: int = 5, test_ratio: float = TEST_SIZE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list, list]:
    """
    Identifies contiguous 1-minute blocks (without any gap/dropouts)
    and constructs sliding windows (input_steps -> output_steps).
    Splits by entire chronological blocks (80% train blocks, 20% test blocks)
    guaranteeing ZERO boundary overlap between training and testing data.
    """
    required_len = input_steps + output_steps
    time_diff = df["TIMESTAMP"].diff().dt.total_seconds() / 60.0
    df["block_id"] = (time_diff != 1.0).cumsum()

    feature_names = []
    target_names = [f"INVPWR_lead_{i+1}" for i in range(output_steps)]
    channels = ["POAIR1", "SEPTMA", "INVPWR"]
    for step in range(input_steps, 0, -1):
        for ch in channels:
            feature_names.append(f"{ch}_lag_{step}")

    # Collect valid blocks that have at least 125 continuous minutes
    block_ids = df["block_id"].unique()
    valid_blocks = []
    for b_id in block_ids:
        sub = df[df["block_id"] == b_id]
        if len(sub) >= required_len:
            valid_blocks.append(sub)

    # Split by blocks chronologically: 80% train blocks, 20% test blocks
    n_train_blocks = int(len(valid_blocks) * (1.0 - test_ratio))
    train_blocks = valid_blocks[:n_train_blocks]
    test_blocks = valid_blocks[n_train_blocks:]

    def build_samples_from_blocks(blocks):
        feats, targets = [], []
        for block in blocks:
            vals_feat = block[channels].values
            vals_targ = block["INVPWR"].values
            n_samples = len(block) - required_len + 1
            for i in range(n_samples):
                feats.append(vals_feat[i : i + input_steps].flatten())
                targets.append(vals_targ[i + input_steps : i + required_len])
        return np.array(feats, dtype=np.float32), np.array(targets, dtype=np.float32)

    X_train, y_train = build_samples_from_blocks(train_blocks)
    X_test, y_test = build_samples_from_blocks(test_blocks)

    print(f"Total contiguous blocks >= {required_len}m: {len(valid_blocks)}")
    print(f"  Train blocks: {len(train_blocks)} -> {len(X_train):,} samples")
    print(f"  Test blocks:  {len(test_blocks)} -> {len(X_test):,} samples")
    print("  Zero temporal overlap guaranteed across the train/test boundary.")
    return X_train, y_train, X_test, y_test, feature_names, target_names


def build_and_save_orlando_dataset(
    output_dir: Path = FPV_PROCESSED_DIR,
) -> Dict[str, np.ndarray]:
    """
    Executes full pipeline:
    1. Load and clean raw telemetry
    2. Extract contiguous sliding windows with block-level chronological splitting
    3. Leakage-free MinMax scaling
    4. Save arrays and metadata
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    scalers_dir = MODELS_DIR / "scalers_orlando"
    scalers_dir.mkdir(parents=True, exist_ok=True)

    df_clean = load_and_clean_orlando_telemetry()
    (
        X_train_raw, y_train_raw,
        X_test_raw, y_test_raw,
        feature_names, target_names
    ) = extract_continuous_sliding_windows(df_clean)

    print(f"Chronological Block Split: {len(X_train_raw):,} Train | {len(X_test_raw):,} Test")

    # Fit Scalers strictly on training set
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_train = scaler_X.fit_transform(X_train_raw)
    X_test = scaler_X.transform(X_test_raw)

    y_train = scaler_y.fit_transform(y_train_raw)
    y_test = scaler_y.transform(y_test_raw)

    # Save processed arrays and scalers
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_test.npy", y_test)
    np.save(output_dir / "y_test_raw_watts.npy", y_test_raw)

    joblib.dump(scaler_X, scalers_dir / "scaler_X.joblib")
    joblib.dump(scaler_y, scalers_dir / "scaler_y.joblib")
    joblib.dump(feature_names, output_dir / "feature_names.joblib")
    joblib.dump(target_names, output_dir / "target_names.joblib")

    print(f"Successfully saved processed Orlando dataset to: {output_dir}")
    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "y_test_raw": y_test_raw, "scaler_y": scaler_y
    }


if __name__ == "__main__":
    build_and_save_orlando_dataset()
