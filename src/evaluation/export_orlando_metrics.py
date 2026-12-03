"""
Recompute Orlando evaluation metrics directly from saved artifacts.

Purpose: (1) audit that the numbers in outputs/metrics/*.csv are reproducible from
the saved test arrays and trained models, and (2) export per-horizon (t+1..t+5)
MAE/RMSE so that report figures can be generated from files, never typed by hand.

Reads:  data/processed_orlando/{X_test,y_test_raw_watts}.npy, scalers, saved sklearn models
Writes: outputs/metrics/orlando_per_horizon_metrics.csv
"""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

DATA = ROOT / "data" / "processed_orlando"
MODELS = ROOT / "outputs" / "models"
METRICS = ROOT / "outputs" / "metrics"


def per_horizon(y_true: np.ndarray, y_pred: np.ndarray):
    err = y_true - y_pred
    return np.mean(np.abs(err), axis=0), np.sqrt(np.mean(err ** 2, axis=0))


def main():
    X_test = np.load(DATA / "X_test.npy")
    y_test = np.load(DATA / "y_test.npy")
    y_raw = np.load(DATA / "y_test_raw_watts.npy")
    scaler_X = joblib.load(MODELS / "scalers_orlando" / "scaler_X.joblib")
    scaler_y = joblib.load(MODELS / "scalers_orlando" / "scaler_y.joblib")

    # Consistency check: inverse-scaled y_test must equal the stored raw-Watt targets
    max_diff = float(np.max(np.abs(scaler_y.inverse_transform(y_test) - y_raw)))
    print(f"Max |inverse(y_test) - y_test_raw_watts| = {max_diff:.4f} W")

    preds = {}
    # Persistence: INVPWR at time t is the last column of the 360-feature window
    y_t = scaler_X.inverse_transform(X_test)[:, -1]
    preds["Persistence"] = np.tile(y_t[:, None], (1, 5))

    rf = joblib.load(MODELS / "orlando_random_forest.joblib")
    preds["Random Forest (scikit-learn)"] = scaler_y.inverse_transform(rf.predict(X_test))

    gbt = joblib.load(MODELS / "orlando_gradient_boosted_trees.joblib")
    gbt_scaled = np.column_stack([m.predict(X_test) for m in gbt])
    preds["GBT (scikit-learn)"] = scaler_y.inverse_transform(gbt_scaled)

    rows = []
    for name, y_pred in preds.items():
        mae, rmse = per_horizon(y_raw, y_pred)
        for k in range(5):
            rows.append({"Model": name, "Horizon": f"t+{k+1}",
                         "MAE_W": round(float(mae[k]), 2), "RMSE_W": round(float(rmse[k]), 2)})
        print(f"{name:32s} avg MAE = {mae.mean():8.2f} W   avg RMSE = {rmse.mean():8.2f} W")

    out = METRICS / "orlando_per_horizon_metrics.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved: {out}")
    print(f"Test samples: {len(X_test):,}")


if __name__ == "__main__":
    main()
