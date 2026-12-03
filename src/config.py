"""
Project Configuration
Defines central constants, paths, and model hyperparameters for the
Photovoltaic Power Forecasting pipeline.
"""
import os
from pathlib import Path

# Automatically configure JAVA_HOME for PySpark if not set
JAVA_17_HOME = "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
if Path(JAVA_17_HOME).exists():
    os.environ.setdefault("JAVA_HOME", JAVA_17_HOME)
    if "/opt/homebrew/opt/openjdk@17/bin" not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"/opt/homebrew/opt/openjdk@17/bin:{os.environ.get('PATH', '')}"

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_SAMPLE_DIR = DATA_DIR / "sample"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
METRICS_DIR = OUTPUTS_DIR / "metrics"

# Reference dataset column names (matching Andrade et al. 2023)
INPUT_LABELS = ["Radiacao_Avg", "Temp_Cel_Avg", "Potencia_FV_Avg"]
TARGET_LABEL = "Potencia_FV_Avg"
TIMESTAMP_COL = "TIMESTAMP"

# Time-series sequence parameters
INPUT_STEPS = 120   # 120 historical minutes lookback
OUTPUT_STEPS = 5    # 5 minutes ahead forecast horizon

# Train / Test split parameters (Chronological, no shuffling)
TEST_SIZE = 0.2     # 20% reserved for testing (final chronological period)
VAL_SIZE = 0.2      # 20% of training data reserved for validation

# Spark MLlib Tree Model Parameters
RF_NUM_TREES = 100
RF_MAX_DEPTH = 10
GBT_MAX_ITER = 50
GBT_MAX_DEPTH = 5
RANDOM_SEED = 42
