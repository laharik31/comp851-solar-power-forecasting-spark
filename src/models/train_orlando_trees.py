"""
Orlando Floating Solar PV — Tree Models Training & Benchmarking Module
Trains Multi-Output Random Forest and Gradient Boosted Tree models on real Orlando FPV data.
Measures training time, inference latency, MAE (Watts), and RMSE (Watts) across t+1 to t+5 horizons.
Saves models to outputs/models/ and metrics to outputs/metrics/.
"""
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import MODELS_DIR, METRICS_DIR, RANDOM_SEED

FPV_PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed_orlando"
ORLANDO_CAPACITY_WATTS = 27600.0  # 27.6 kW Inverter AC Rating


def evaluate_persistence_baseline(X_test: np.ndarray, y_test_raw: np.ndarray, scaler_X) -> dict:
    """Computes persistence baseline (y_pred = y_t) across 5 horizon minutes."""
    # INVPWR lag 1 is the last column in X (index -1)
    y_t_unscaled = scaler_X.inverse_transform(X_test)[:, -1]
    y_pred_persist = np.tile(y_t_unscaled[:, np.newaxis], (1, 5))

    mae = np.mean(np.abs(y_test_raw - y_pred_persist), axis=0)
    rmse = np.sqrt(np.mean((y_test_raw - y_pred_persist) ** 2, axis=0))

    return {
        "Model": "Persistence Baseline",
        "Avg_MAE_Watts": round(float(np.mean(mae)), 2),
        "Avg_RMSE_Watts": round(float(np.mean(rmse)), 2),
        "MAE_Percent_Capacity": round(float(np.mean(mae) / ORLANDO_CAPACITY_WATTS * 100), 2),
        "RMSE_Percent_Capacity": round(float(np.mean(rmse) / ORLANDO_CAPACITY_WATTS * 100), 2),
        "MAE_t1": round(float(mae[0]), 2),
        "MAE_t5": round(float(mae[4]), 2),
        "RMSE_t1": round(float(rmse[0]), 2),
        "RMSE_t5": round(float(rmse[4]), 2),
        "Total_Train_Time_Sec": 0.0,
        "Inference_Latency_ms_per_sample": 0.001
    }


def train_and_eval_tree_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test_raw: np.ndarray,
    scaler_y
) -> dict:
    """Trains multi-output regressor across 5 horizons and benchmarks performance."""
    print(f"\n--- Training {model_name} on {len(X_train):,} Orlando FPV samples ---")
    start_train = time.time()

    if model_name == "Random Forest":
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
    elif model_name == "Gradient Boosted Trees":
        # Multi-output GBT via 5 separate estimators
        models = []
        for step in range(5):
            gbt = GradientBoostingRegressor(
                n_estimators=50,
                max_depth=5,
                random_state=RANDOM_SEED
            )
            gbt.fit(X_train, y_train[:, step])
            models.append(gbt)
        model = models
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    total_train_time = time.time() - start_train

    # Benchmark inference latency
    start_infer = time.time()
    if model_name == "Random Forest":
        preds_scaled = model.predict(X_test)
    else:
        preds_scaled = np.column_stack([m.predict(X_test) for m in model])
    total_infer_time = time.time() - start_infer
    infer_latency_ms = (total_infer_time / len(X_test)) * 1000.0

    # Unscale predictions to original Watts
    preds_watts = scaler_y.inverse_transform(preds_scaled)

    # Compute metrics per horizon
    mae = np.mean(np.abs(y_test_raw - preds_watts), axis=0)
    rmse = np.sqrt(np.mean((y_test_raw - preds_watts) ** 2, axis=0))

    avg_mae = round(float(np.mean(mae)), 2)
    avg_rmse = round(float(np.mean(rmse)), 2)

    # Save model
    model_save_path = MODELS_DIR / f"orlando_{model_name.lower().replace(' ', '_')}.joblib"
    joblib.dump(model, model_save_path)
    print(f"Model saved to: {model_save_path}")

    record = {
        "Model": model_name,
        "Avg_MAE_Watts": avg_mae,
        "Avg_RMSE_Watts": avg_rmse,
        "MAE_Percent_Capacity": round(float(avg_mae / ORLANDO_CAPACITY_WATTS * 100), 2),
        "RMSE_Percent_Capacity": round(float(avg_rmse / ORLANDO_CAPACITY_WATTS * 100), 2),
        "MAE_t1": round(float(mae[0]), 2),
        "MAE_t5": round(float(mae[4]), 2),
        "RMSE_t1": round(float(rmse[0]), 2),
        "RMSE_t5": round(float(rmse[4]), 2),
        "Total_Train_Time_Sec": round(total_train_time, 2),
        "Inference_Latency_ms_per_sample": round(infer_latency_ms, 3)
    }

    print(f"Results for {model_name}:")
    print(f"  Avg MAE:  {avg_mae} W ({record['MAE_Percent_Capacity']}%)")
    print(f"  Avg RMSE: {avg_rmse} W ({record['RMSE_Percent_Capacity']}%)")
    print(f"  Training Time: {round(total_train_time, 2)} s")
    print(f"  Inference Latency: {round(infer_latency_ms, 3)} ms / sample")
    return record


def run_orlando_experiments():
    """Runs persistence baseline, Random Forest, and GBT on Orlando FPV dataset."""
    X_train = np.load(FPV_PROCESSED_DIR / "X_train.npy")
    y_train = np.load(FPV_PROCESSED_DIR / "y_train.npy")
    X_test = np.load(FPV_PROCESSED_DIR / "X_test.npy")
    y_test_raw = np.load(FPV_PROCESSED_DIR / "y_test_raw_watts.npy")

    scaler_X = joblib.load(MODELS_DIR / "scalers_orlando" / "scaler_X.joblib")
    scaler_y = joblib.load(MODELS_DIR / "scalers_orlando" / "scaler_y.joblib")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    # 1. Persistence Baseline
    p_rec = evaluate_persistence_baseline(X_test, y_test_raw, scaler_X)
    records.append(p_rec)

    # 2. Random Forest
    rf_rec = train_and_eval_tree_model(
        "Random Forest", X_train, y_train, X_test, y_test_raw, scaler_y
    )
    records.append(rf_rec)

    # 3. Gradient Boosted Trees
    gbt_rec = train_and_eval_tree_model(
        "Gradient Boosted Trees", X_train, y_train, X_test, y_test_raw, scaler_y
    )
    records.append(gbt_rec)

    df_results = pd.DataFrame(records)
    out_csv = METRICS_DIR / "orlando_tree_models_comparison.csv"
    df_results.to_csv(out_csv, index=False)

    print("\n" + "=" * 65)
    print("ORLANDO FLOATING PV — EXPERIMENT COMPARISON SUMMARY")
    print("=" * 65)
    print(df_results[[
        "Model", "Avg_MAE_Watts", "Avg_RMSE_Watts",
        "MAE_Percent_Capacity", "RMSE_Percent_Capacity", "Total_Train_Time_Sec"
    ]].to_string(index=False))
    print("=" * 65)
    print(f"Saved full comparison table to: {out_csv}")


if __name__ == "__main__":
    run_orlando_experiments()
