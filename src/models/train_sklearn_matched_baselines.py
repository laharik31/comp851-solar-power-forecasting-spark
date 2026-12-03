"""
Matched Single-Node Scikit-Learn Baselines for Fair Spark MLlib Comparison
Addresses two apples-to-apples gaps in the midterm comparison:
1. 5x Single-Output Random Forest (n_estimators=100, max_depth=12, max_features=1.0, n_jobs=-1)
   matches Spark MLlib's 5 separate single-output forests (500 trees total) rather than
   comparing Spark's 500 trees against scikit-learn's single 100-tree multi-output forest.
2. 5x HistGradientBoostingRegressor (max_iter=50, max_depth=5, learning_rate=0.1, max_bins=32)
   provides a multi-core histogram-binned GBT baseline matching Spark MLlib's binned GBT
   (alongside the already-measured single-threaded exact GradientBoostingRegressor).
Also exports predictions for the already-trained midterm models so all models share one
uniform prediction & evaluation format.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import DATA_DIR, METRICS_DIR, MODELS_DIR, OUTPUTS_DIR, RANDOM_SEED  # noqa: E402

ORLANDO_CAPACITY_WATTS = 27600.0
PROCESSED_DIR = DATA_DIR / "processed_orlando"
PREDS_DIR = OUTPUTS_DIR / "predictions"


def evaluate_matrix(name: str, y_true: np.ndarray, y_pred: np.ndarray, fit_times: list, infer_sec: float):
    err = y_true - y_pred
    mae = np.mean(np.abs(err), axis=0)
    rmse = np.sqrt(np.mean(err ** 2, axis=0))
    avg_mae = float(np.mean(mae))
    avg_rmse = float(np.mean(rmse))
    total_fit = float(sum(fit_times))

    summary = {
        "Model": name,
        "Framework": "scikit-learn",
        "Avg_MAE_Watts": round(avg_mae, 2),
        "Avg_RMSE_Watts": round(avg_rmse, 2),
        "MAE_Percent_Capacity": round(avg_mae / ORLANDO_CAPACITY_WATTS * 100.0, 2),
        "RMSE_Percent_Capacity": round(avg_rmse / ORLANDO_CAPACITY_WATTS * 100.0, 2),
        "MAE_t1": round(float(mae[0]), 2),
        "MAE_t5": round(float(mae[4]), 2),
        "RMSE_t1": round(float(rmse[0]), 2),
        "RMSE_t5": round(float(rmse[4]), 2),
        "Total_Train_Time_Sec": round(total_fit, 2),
        "Total_Eval_Time_Sec": round(infer_sec, 3),
        "Inference_Latency_ms_per_sample": round((infer_sec / len(y_true)) * 1000.0, 4),
    }
    per_h = [
        {
            "Model": name,
            "Horizon": f"t+{k+1}",
            "MAE_W": round(float(mae[k]), 2),
            "RMSE_W": round(float(rmse[k]), 2),
            "Fit_Time_Sec": round(float(fit_times[k]), 3) if k < len(fit_times) else 0.0,
        }
        for k in range(5)
    ]
    return summary, per_h


def run_matched_sklearn_baselines():
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train_scaled = np.load(PROCESSED_DIR / "y_train.npy")
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test_raw = np.load(PROCESSED_DIR / "y_test_raw_watts.npy")
    scaler_X = joblib.load(MODELS_DIR / "scalers_orlando" / "scaler_X.joblib")
    scaler_y = joblib.load(MODELS_DIR / "scalers_orlando" / "scaler_y.joblib")
    y_train_raw = scaler_y.inverse_transform(y_train_scaled)

    # Export predictions from existing midterm models for unified analysis
    y_t = scaler_X.inverse_transform(X_test)[:, -1]
    np.save(PREDS_DIR / "persistence_preds_watts.npy", np.tile(y_t[:, None], (1, 5)).astype(np.float32))

    rf_multi_path = MODELS_DIR / "orlando_random_forest.joblib"
    if rf_multi_path.exists():
        rf_multi = joblib.load(rf_multi_path)
        preds_rf_multi = scaler_y.inverse_transform(rf_multi.predict(X_test)).astype(np.float32)
        np.save(PREDS_DIR / "sklearn_rf_multi_preds_watts.npy", preds_rf_multi)

    gbt_exact_path = MODELS_DIR / "orlando_gradient_boosted_trees.joblib"
    if gbt_exact_path.exists():
        gbt_exact = joblib.load(gbt_exact_path)
        preds_gbt_exact = scaler_y.inverse_transform(
            np.column_stack([m.predict(X_test) for m in gbt_exact])
        ).astype(np.float32)
        np.save(PREDS_DIR / "sklearn_gbt_exact_preds_watts.npy", preds_gbt_exact)

    summary_rows = []
    per_horizon_rows = []

    # 1. 5x Single-Output Random Forest (true 1-to-1 match with Spark MLlib RF: 5 x 100 trees, depth 10, max_features=1/3)
    print("\n--- Training 5x Single-Output RF (scikit-learn: 5x100 trees, depth=10, max_features=1/3, n_jobs=-1) ---")
    rf_models, rf_fit_times = [], []
    for k in range(5):
        t0 = time.perf_counter()
        reg = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            max_features=1.0 / 3.0,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        reg.fit(X_train, y_train_raw[:, k])
        dt = time.perf_counter() - t0
        rf_fit_times.append(dt)
        rf_models.append(reg)
        print(f"  t+{k+1}: fit = {dt:.2f}s")

    t_inf0 = time.perf_counter()
    preds_rf_5x = np.column_stack([m.predict(X_test) for m in rf_models]).astype(np.float32)
    rf_infer_sec = time.perf_counter() - t_inf0
    np.save(PREDS_DIR / "sklearn_rf_5x_preds_watts.npy", preds_rf_5x)
    joblib.dump(rf_models, MODELS_DIR / "orlando_rf_5x_single_output.joblib")

    s_rf, h_rf = evaluate_matrix(
        "RF 5x Single-Output (scikit-learn)", y_test_raw, preds_rf_5x, rf_fit_times, rf_infer_sec
    )
    summary_rows.append(s_rf)
    per_horizon_rows.extend(h_rf)
    print(f"==> RF 5x Single-Output: Avg MAE = {s_rf['Avg_MAE_Watts']} W | "
          f"Avg RMSE = {s_rf['Avg_RMSE_Watts']} W | Total Fit = {s_rf['Total_Train_Time_Sec']}s")

    # 2. 5x HistGradientBoostingRegressor (histogram-binned match to Spark MLlib GBT: 50 iter, depth 5, 32 bins)
    print("\n--- Training 5x HistGBT (scikit-learn: 50 iter, depth=5, lr=0.1, max_bins=32) ---")
    hgb_models, hgb_fit_times = [], []
    for k in range(5):
        t0 = time.perf_counter()
        reg = HistGradientBoostingRegressor(
            max_iter=50,
            max_depth=5,
            learning_rate=0.1,
            max_bins=32,
            early_stopping=False,
            random_state=RANDOM_SEED,
        )
        reg.fit(X_train, y_train_raw[:, k])
        dt = time.perf_counter() - t0
        hgb_fit_times.append(dt)
        hgb_models.append(reg)
        print(f"  t+{k+1}: fit = {dt:.2f}s")

    t_inf0 = time.perf_counter()
    preds_hgb = np.column_stack([m.predict(X_test) for m in hgb_models]).astype(np.float32)
    hgb_infer_sec = time.perf_counter() - t_inf0
    np.save(PREDS_DIR / "sklearn_hgb_preds_watts.npy", preds_hgb)
    joblib.dump(hgb_models, MODELS_DIR / "orlando_hist_gbt.joblib")

    s_hgb, h_hgb = evaluate_matrix(
        "HistGBT (scikit-learn)", y_test_raw, preds_hgb, hgb_fit_times, hgb_infer_sec
    )
    summary_rows.append(s_hgb)
    per_horizon_rows.extend(h_hgb)
    print(f"==> HistGBT: Avg MAE = {s_hgb['Avg_MAE_Watts']} W | "
          f"Avg RMSE = {s_hgb['Avg_RMSE_Watts']} W | Total Fit = {s_hgb['Total_Train_Time_Sec']}s")

    pd.DataFrame(summary_rows).to_csv(METRICS_DIR / "sklearn_matched_comparison.csv", index=False)
    pd.DataFrame(per_horizon_rows).to_csv(METRICS_DIR / "sklearn_matched_per_horizon.csv", index=False)
    with open(METRICS_DIR / "sklearn_matched_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                "models": summary_rows,
            },
            f,
            indent=2,
        )
    print("\nSaved matched scikit-learn metrics and predictions.")


if __name__ == "__main__":
    run_matched_sklearn_baselines()
