"""
Persistence Baseline Model
Calculates the standard reference baseline for solar time-series forecasting:
Prediction for t+k is simply the most recent observed value at time t.
Computes MAE and RMSE unscaled (in Watts) across each of the 5 horizon steps.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import DATA_PROCESSED_DIR, MODELS_DIR, METRICS_DIR, TARGET_LABEL


def evaluate_persistence(data_dir: Path = DATA_PROCESSED_DIR, scalers_dir: Path = MODELS_DIR / "scalers"):
    """Evaluates persistence baseline on test set."""
    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")
    feature_names = joblib.load(data_dir / "feature_names.joblib")
    scaler_target = joblib.load(scalers_dir / f"scaler_{TARGET_LABEL}.joblib")

    # In our lag structure, the most recent observed value at time t is lag 1 of TARGET_LABEL
    recent_col_name = f"{TARGET_LABEL}_lag_1"
    recent_idx = feature_names.index(recent_col_name)
    y_t = X_test[:, recent_idx]  # Shape: (N,)

    # Persistence prediction: repeat y_t across all 5 horizon minutes
    y_pred_scaled = np.tile(y_t[:, np.newaxis], (1, 5))

    # Inverse transform to original Watts
    y_test_watts = scaler_target.inverse_transform(y_test)
    y_pred_watts = scaler_target.inverse_transform(y_pred_scaled)

    # Calculate metrics
    mae_per_step = np.mean(np.abs(y_test_watts - y_pred_watts), axis=0)
    rmse_per_step = np.sqrt(np.mean((y_test_watts - y_pred_watts) ** 2, axis=0))

    results = []
    for step in range(5):
        results.append({
            "Horizon_Minute": f"t+{step+1}",
            "MAE_Watts": round(float(mae_per_step[step]), 2),
            "RMSE_Watts": round(float(rmse_per_step[step]), 2)
        })

    summary_df = pd.DataFrame(results)
    avg_mae = round(float(np.mean(mae_per_step)), 2)
    avg_rmse = round(float(np.mean(rmse_per_step)), 2)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(METRICS_DIR / "persistence_baseline_results.csv", index=False)

    print("=" * 45)
    print("PERSISTENCE BASELINE EVALUATION (UNSCALED WATTS)")
    print("=" * 45)
    print(summary_df.to_string(index=False))
    print("-" * 45)
    print(f"Average MAE:  {avg_mae} W")
    print(f"Average RMSE: {avg_rmse} W")
    print("=" * 45)
    return summary_df


if __name__ == "__main__":
    evaluate_persistence()
