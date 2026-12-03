"""
Data Loader Module
Reads Campbell Scientific .dat files and standard CSV solar telemetry files.
Handles header skipping, column alignment, timestamp parsing, and basic cleaning.
"""
from pathlib import Path
from typing import List, Union
import pandas as pd


def read_single_dat(filepath: Union[str, Path]) -> pd.DataFrame:
    """
    Reads a single Campbell Scientific TOA5 .dat file.
    Row 0: Logger metadata (skipped)
    Row 1: Column headers
    Row 2: Engineering units (skipped)
    Row 3: Aggregation type (skipped)
    Row 4+: Data rows
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Read data skipping 3 header lines
    df = pd.read_csv(path, skiprows=3)
    # Read headers from row index 1
    df_headers = pd.read_csv(path, header=1, nrows=0)
    df.columns = [c.strip().replace('"', '') for c in df_headers.columns]

    # Drop non-telemetry columns if present
    cols_to_drop = ["RECORD", "Excedente_Avg", "Compra_Avg"]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors="ignore")

    # Clean numeric columns
    for col in df.columns:
        if col != "TIMESTAMP":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse timestamps
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"])
    return df


def load_all_dat_files(directory: Union[str, Path]) -> pd.DataFrame:
    """
    Recursively scans directory for .dat files, loads and concatenates them,
    sorts chronologically, and removes duplicate timestamps.
    """
    dir_path = Path(directory)
    dat_files = sorted(list(dir_path.rglob("*.dat")))
    if not dat_files:
        raise ValueError(f"No .dat files found in {directory}")

    dfs = []
    for f in dat_files:
        dfs.append(read_single_dat(f))

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values(by="TIMESTAMP").reset_index(drop=True)
    combined = combined.drop_duplicates(subset=["TIMESTAMP"]).reset_index(drop=True)
    return combined
