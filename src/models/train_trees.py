"""
Tree-Based Forecasting Extension Module
Trains Random Forest and Gradient Boosted Tree models for 5-minute PV power forecasting.
Measures training duration, inference latency, MAE, and RMSE unscaled in Watts.
"""
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import (
    DATA_PROCESSED_DIR, MODELS_DIR, METRICS_DIR, TARGET_LABEL,
    RF_NUM_TREES, RF_MAX_DEPTH, GBT_MAX_ITER, GBT_MAX_DEPTH, RANDOM_SEED
)


def train_and_evaluate_multioutput_trees(model_type: str = "Random Forest"):
    """
    Trains 5 independent regressors (one per horizon step t+1 to t+5) to match
    the multi-step forecast of the original neural networks.
    """
    X_train = np.load(DATA_PROCESSED_DIR / "X_train.npy")
    y_train = np.load(DATA_PROCESSED_DIR / "y_train.npy")
    X_test = np.load(DATA_PROCESSED_DIR / "X_test.npy")
    y_test = np.load(DATA_PROCESSED_DIR / "y_test.npy")
    scaler_target = joblib.load(MODELS_DIR / "scalers" / f"scaler_{TARGET_LABEL}.joblib")

    print(f"\nTraining {model_type} models across 5 horizon minutes...")
    models = []
    start_train_time = time.time()

    for step in range(5):
        y_train_step = y_train[:, step]
        if model_type == "Random Forest":
            reg = RandomForestRegressor(
                n_estimators=RF_NUM_TREES,
                max_depth=RF_MAX_DEPTH,
                random_state=RANDOM_SEED,
                n_jobs=-1
            )
        elif model_type == "Gradient Boosted Trees":
            reg = GradientBoostingRegressor(
                n_estimators=GBT_MAX_ITER,
                max_depth=GBT_MAX_DEPTH,
                random_state=RANDOM_SEED
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        reg.fit(X_train, y_train_step)
        models.append(reg)

    total_train_time = time.time() - start_train_time

    # Inference benchmark
    start_infer_time = time.time()
    preds_scaled = np.column_stack([m.predict(X_test) for m in models])
    total_infer_time = time.time() - start_infer_time
    infer_latency_ms = (total_infer_time / len(X_test)) * 1000.0

    # Inverse transform to original Watts
    y_test_watts = scaler_target.inverse_transform(y_test)
    preds_watts = scaler_target.inverse_transform(preds_scaled)

    # Compute metrics per horizon minute
    mae_per_step = np.mean(np.abs(y_test_watts - preds_watts), axis=0)
    rmse_per_step = np.sqrt(np.mean((y_test_watts - preds_watts) ** 2, axis=0))

    avg_mae = round(float(np.mean(mae_per_step)), 2)
    avg_rmse = round(float(np.mean(rmse_per_step)), 2)

    # Save models
    save_path = MODELS_DIR / f"{model_type.lower().replace(' ', '_')}_models.joblib"
    joblib.dump(models, save_path)

    metrics_record = {
        "Model": model_type,
        "Avg_MAE_Watts": avg_mae,
        "Avg_RMSE_Watts": avg_rmse,
        "MAE_t1": round(float(mae_per_step[0]), 2),
        "MAE_t5": round(float(mae_per_step[4]), 2),
        "RMSE_t1": round(float(rmse_per_step[0]), 2),
        "RMSE_t5": round(float(rmse_per_step[4]), 2),
        "Total_Train_Time_Sec": round(total_train_time, 2),
        "Inference_Latency_ms_per_sample": round(infer_latency_ms, 3)
    }

    print("=" * 55)
    print(f"{model_type.upper()} RESULTS")
    print("=" * 55)
    print(f"  Avg MAE:              {avg_mae} W")
    print(f"  Avg RMSE:             {avg_rmse} W")
    print(f"  Total Training Time:  {round(total_train_time, 2)} s")
    print(f"  Inference Latency:    {round(infer_latency_ms, 3)} ms / sample")
    print("=" * 55)

    return metrics_record


def run_tree_experiments():
    """Runs both Random Forest and Gradient Boosted Trees and exports comparison table."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    # Persistence baseline
    persistence_csv = METRICS_DIR / "persistence_baseline_results.csv"
    if persistence_csv.exists():
        df_p = pd.read_csv(persistence_csv)
        records.append({
            "Model": "Persistence Baseline",
            "Avg_MAE_Watts": round(df_p["MAE_Watts"].mean(), 2),
            "Avg_RMSE_Watts": round(df_p["RMSE_Watts"].mean(), 2),
            "MAE_t1": df_p.loc[0, "MAE_Watts"],
            "MAE_t5": df_p.loc[4, "MAE_Watts"],
            "RMSE_t1": df_p.loc[0, "RMSE_Watts"],
            "RMSE_t5": df_p.loc[4, "RMSE_Watts"],
            "Total_Train_Time_Sec": 0.0,
            "Inference_Latency_ms_per_sample": 0.001
        })

    # Random Forest
    rf_record = train_and_evaluate_multioutput_trees("Random Forest")
    records.append(rf_record)

    # GBT
    gbt_record = train_and_evaluate_multioutput_trees("Gradient Boosted Trees")
    records.append(gbt_record)

    comparison_df = pd.DataFrame(records)
    comparison_df.to_csv(METRICS_DIR / "tree_models_comparison.csv", index=False)
    print("\nFINAL MODEL COMPARISON SUMMARY:")
    print(comparison_df[["Model", "Avg_MAE_Watts", "Avg_RMSE_Watts", "Total_Train_Time_Sec"]].to_string(index=False))


if __name__ == "__main__":
    run_tree_experiments()
