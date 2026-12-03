"""
Time-Series Lag Feature Engineering & Sequence Builder
Implements 120-minute historical lookback window and 5-minute future target creation.
Provides clean chronological train/test splits and MinMaxScaler normalization without leakage.
"""
from typing import Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import (
    INPUT_LABELS, TARGET_LABEL, INPUT_STEPS, OUTPUT_STEPS,
    TEST_SIZE, DATA_PROCESSED_DIR, MODELS_DIR
)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Removes NaNs and clips negative sensor readings to 0."""
    cleaned = df[INPUT_LABELS].copy()
    cleaned = cleaned.dropna().reset_index(drop=True)
    # Clip negative measurements (sensor noise at night)
    for col in INPUT_LABELS:
        cleaned[col] = cleaned[col].clip(lower=0.0)
    return cleaned


def fit_and_scale(
    train_df: pd.DataFrame, test_df: pd.DataFrame, save_scalers_dir: Path = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, MinMaxScaler]]:
    """
    Fits MinMaxScaler per column on the training set ONLY to prevent leakage,
    then transforms both train and test sets.
    """
    train_scaled = train_df.copy()
    test_scaled = test_df.copy()
    scalers = {}

    if save_scalers_dir:
        save_scalers_dir.mkdir(parents=True, exist_ok=True)

    for col in INPUT_LABELS:
        scaler = MinMaxScaler(feature_range=(0, 1))
        train_scaled[col] = scaler.fit_transform(train_df[[col]].values)
        test_scaled[col] = scaler.transform(test_df[[col]].values)
        scalers[col] = scaler
        if save_scalers_dir:
            joblib.dump(scaler, save_scalers_dir / f"scaler_{col}.joblib")

    return train_scaled, test_scaled, scalers


def build_lagged_tabular_dataset(
    df: pd.DataFrame, input_steps: int = INPUT_STEPS, output_steps: int = OUTPUT_STEPS
) -> Tuple[np.ndarray, np.ndarray, list, list]:
    """
    Converts 1-minute sequential data into tabular feature matrix:
    - X: (N, 360) -> 120 lags for each of the 3 features (t-120 to t-1)
    - y: (N, 5)   -> 5 lead targets for Potencia_FV_Avg (t to t+4)
    """
    feature_cols = []
    dict_lags = {}
    # Build lag columns
    for step in range(input_steps, 0, -1):
        for col in INPUT_LABELS:
            col_name = f"{col}_lag_{step}"
            dict_lags[col_name] = df[col].shift(step)
            feature_cols.append(col_name)

    # Build target columns (leads 1 to 5 corresponding to t to t+4)
    target_cols = []
    for step in range(output_steps):
        col_name = f"{TARGET_LABEL}_lead_{step + 1}"
        dict_lags[col_name] = df[TARGET_LABEL].shift(-step)
        target_cols.append(col_name)

    # Construct single DataFrame and drop edge rows with NaN from shifting
    df_lags = pd.DataFrame(dict_lags, index=df.index)
    valid = df_lags.dropna().reset_index(drop=True)
    X = valid[feature_cols].values
    y = valid[target_cols].values
    return X, y, feature_cols, target_cols


def prepare_and_save_dataset(
    raw_df: pd.DataFrame,
    output_dir: Path = DATA_PROCESSED_DIR,
    scalers_dir: Path = MODELS_DIR / "scalers"
) -> Dict[str, np.ndarray]:
    """
    Full preparation pipeline:
    1. Clean raw measurements
    2. Chronological 80/20 train/test split
    3. Leakage-free MinMax scaling
    4. 120-lag feature engineering and 5-lead target construction
    5. Save arrays for model training
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned = clean_dataframe(raw_df)

    # Chronological split
    split_idx = int(len(cleaned) * (1.0 - TEST_SIZE))
    train_raw = cleaned.iloc[:split_idx].reset_index(drop=True)
    test_raw = cleaned.iloc[split_idx:].reset_index(drop=True)

    # Scale
    train_scaled, test_scaled, scalers = fit_and_scale(train_raw, test_raw, scalers_dir)

    # Lag features
    X_train, y_train, feature_cols, target_cols = build_lagged_tabular_dataset(train_scaled)
    X_test, y_test, _, _ = build_lagged_tabular_dataset(test_scaled)

    # Save
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_test.npy", y_test)
    joblib.dump(feature_cols, output_dir / "feature_names.joblib")
    joblib.dump(target_cols, output_dir / "target_names.joblib")

    print(f"Dataset successfully processed and saved to: {output_dir}")
    print(f"  X_train shape: {X_train.shape} (Samples x Features)")
    print(f"  y_train shape: {y_train.shape} (Samples x 5-minute Horizon)")
    print(f"  X_test shape:  {X_test.shape}")
    print(f"  y_test shape:  {y_test.shape}")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "scalers": scalers
    }
