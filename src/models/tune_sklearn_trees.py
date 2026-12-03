"""
Chronological Block-Separated Hyperparameter Tuning & Refit — scikit-learn (RF 5x & HistGBT 5x)
Implements strict train / validation / test model selection on the Orlando FPV dataset:
- Inner-train: first 132 contiguous blocks (38,099 windows)
- Validation:  final 33 training blocks (11,294 windows), separated by 13.82h gap, zero overlap
- Held-out test: 42 contiguous blocks (17,402 windows), separated by 13.88h gap, untouched during tuning

Protocol:
- Fits MinMaxScaler strictly on inner-train during validation search (zero validation leakage).
- Evaluates identical candidate grids to Spark MLlib across all 5 forecast horizons (t+1..t+5):
    * RF 5x:      n_estimators in {50, 100} x max_depth in {6, 10} (max_features=1/3) -> 4 configs
    * HistGBT 5x: max_depth in {3, 5} x max_iter in {20, 50} x learning_rate in {0.05, 0.1} (max_bins=32) -> 8 configs
- Checkpoints every completed candidate immediately to outputs/metrics/tuning_sklearn_validation.csv.
- Selects ONE winning configuration per model family by lowest average validation RMSE across 5 horizons.
- Refits each selected configuration on all 165 training blocks (49,393 windows) and evaluates on test.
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
from sklearn.preprocessing import MinMaxScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import DATA_DIR, INPUT_STEPS, METRICS_DIR, MODELS_DIR, OUTPUTS_DIR, OUTPUT_STEPS, RANDOM_SEED, TEST_SIZE  # noqa: E402
from src.preprocessing.fpv_orlando_loader import load_and_clean_orlando_telemetry  # noqa: E402

ORLANDO_CAPACITY_WATTS = 27600.0
PROCESSED_DIR = DATA_DIR / "processed_orlando"
PREDS_DIR = OUTPUTS_DIR / "predictions"
VAL_CSV = METRICS_DIR / "tuning_sklearn_validation.csv"


def load_block_separated_splits():
    """Reconstructs raw arrays and enforces strict 132/33/42 block-separated splits."""
    X_train_scaled_full = np.load(PROCESSED_DIR / "X_train.npy")
    y_train_scaled_full = np.load(PROCESSED_DIR / "y_train.npy")
    X_test_scaled_full = np.load(PROCESSED_DIR / "X_test.npy")
    y_test_raw = np.load(PROCESSED_DIR / "y_test_raw_watts.npy").astype(np.float64)

    scaler_X_full = joblib.load(MODELS_DIR / "scalers_orlando" / "scaler_X.joblib")
    scaler_y_full = joblib.load(MODELS_DIR / "scalers_orlando" / "scaler_y.joblib")
    X_train_raw = scaler_X_full.inverse_transform(X_train_scaled_full)
    y_train_raw = scaler_y_full.inverse_transform(y_train_scaled_full)
    X_test_raw = scaler_X_full.inverse_transform(X_test_scaled_full)

    df_clean = load_and_clean_orlando_telemetry()
    required_len = INPUT_STEPS + OUTPUT_STEPS
    time_diff = df_clean["TIMESTAMP"].diff().dt.total_seconds() / 60.0
    df_clean["block_id"] = (time_diff != 1.0).cumsum()
    valid_blocks = [
        df_clean[df_clean["block_id"] == b]
        for b in df_clean["block_id"].unique()
        if len(df_clean[df_clean["block_id"] == b]) >= required_len
    ]
    n_train_blocks = int(len(valid_blocks) * (1.0 - TEST_SIZE))  # 165
    train_blocks = valid_blocks[:n_train_blocks]
    test_blocks = valid_blocks[n_train_blocks:]
    n_inner_blocks = int(n_train_blocks * 0.8)  # 132
    inner_blocks = train_blocks[:n_inner_blocks]
    val_blocks = train_blocks[n_inner_blocks:]

    n_inner = sum(len(b) - required_len + 1 for b in inner_blocks)
    n_val = sum(len(b) - required_len + 1 for b in val_blocks)
    assert n_inner + n_val == len(X_train_raw)

    inner_val_gap_h = (val_blocks[0]["TIMESTAMP"].min() - inner_blocks[-1]["TIMESTAMP"].max()).total_seconds() / 3600.0
    val_test_gap_h = (test_blocks[0]["TIMESTAMP"].min() - val_blocks[-1]["TIMESTAMP"].max()).total_seconds() / 3600.0
    assert inner_val_gap_h > 0 and val_test_gap_h > 0

    # Inner-train-only feature scaling for strict leakage-free validation search
    inner_scaler_X = MinMaxScaler(feature_range=(0, 1))
    X_inner = inner_scaler_X.fit_transform(X_train_raw[:n_inner]).astype(np.float32)
    X_val = inner_scaler_X.transform(X_train_raw[n_inner:]).astype(np.float32)
    y_inner_raw = y_train_raw[:n_inner].astype(np.float64)
    y_val_raw = y_train_raw[n_inner:].astype(np.float64)

    split_meta = {
        "inner_train_blocks": n_inner_blocks,
        "val_blocks": len(val_blocks),
        "test_blocks": len(test_blocks),
        "inner_train_windows": int(n_inner),
        "val_windows": int(n_val),
        "test_windows": int(len(X_test_raw)),
        "inner_val_obs_gap_hours": round(float(inner_val_gap_h), 2),
        "val_test_obs_gap_hours": round(float(val_test_gap_h), 2),
    }
    return (
        X_inner, y_inner_raw,
        X_val, y_val_raw,
        X_train_scaled_full.astype(np.float32), y_train_raw.astype(np.float64),
        X_test_scaled_full.astype(np.float32), y_test_raw,
        split_meta,
    )


def load_existing_checkpoints() -> pd.DataFrame:
    if VAL_CSV.exists():
        return pd.read_csv(VAL_CSV)
    return pd.DataFrame()


def append_checkpoint(row: dict):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df_existing = load_existing_checkpoints()
    df_new = pd.concat([df_existing, pd.DataFrame([row])], ignore_index=True)
    df_new.to_csv(VAL_CSV, index=False)


def evaluate_5x(models, X_eval, y_eval_raw):
    preds = np.column_stack([m.predict(X_eval) for m in models]).astype(np.float64)
    err = y_eval_raw - preds
    mae_h = np.mean(np.abs(err), axis=0)
    rmse_h = np.sqrt(np.mean(err ** 2, axis=0))
    return preds, mae_h, rmse_h


def run_sklearn_tuning_and_refit():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)

    (
        X_inner, y_inner_raw,
        X_val, y_val_raw,
        X_train_full, y_train_full_raw,
        X_test_full, y_test_raw,
        split_meta,
    ) = load_block_separated_splits()

    print("=" * 78)
    print("SCIKIT-LEARN BLOCK-SEPARATED HYPERPARAMETER TUNING (132 Train / 33 Val / 42 Test)")
    print(
        f"Windows: {split_meta['inner_train_windows']:,} inner-train | "
        f"{split_meta['val_windows']:,} val (gap {split_meta['inner_val_obs_gap_hours']}h) | "
        f"{split_meta['test_windows']:,} test (gap {split_meta['val_test_obs_gap_hours']}h)"
    )
    print("=" * 78)

    existing = load_existing_checkpoints()
    done_keys = set(existing["Config_Key"].tolist()) if not existing.empty else set()

    # 1. RF 5x grid: numTrees in {50, 100} x maxDepth in {6, 10}
    rf_grid = [
        {"n_estimators": n, "max_depth": d}
        for d in [6, 10]
        for n in [50, 100]
    ]
    print("\n--- [1/2] Tuning RF 5x Single-Output (scikit-learn) ---")
    for cfg in rf_grid:
        key = f"sklearn_rf|trees={cfg['n_estimators']}|depth={cfg['max_depth']}"
        if key in done_keys:
            print(f"  [SKIP cached] {key}")
            continue
        models, fit_times = [], []
        for k in range(5):
            t0 = time.perf_counter()
            reg = RandomForestRegressor(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                max_features=1.0 / 3.0,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
            reg.fit(X_inner, y_inner_raw[:, k])
            fit_times.append(time.perf_counter() - t0)
            models.append(reg)
        _, val_mae, val_rmse = evaluate_5x(models, X_val, y_val_raw)
        row = {
            "Framework": "scikit-learn",
            "Family": "RF 5x",
            "Config_Key": key,
            "Params_JSON": json.dumps(cfg),
            "Val_Avg_MAE_W": round(float(np.mean(val_mae)), 2),
            "Val_Avg_RMSE_W": round(float(np.mean(val_rmse)), 2),
            "Val_RMSE_t1": round(float(val_rmse[0]), 2),
            "Val_RMSE_t2": round(float(val_rmse[1]), 2),
            "Val_RMSE_t3": round(float(val_rmse[2]), 2),
            "Val_RMSE_t4": round(float(val_rmse[3]), 2),
            "Val_RMSE_t5": round(float(val_rmse[4]), 2),
            "Val_Fit_Time_Sec": round(float(sum(fit_times)), 2),
        }
        append_checkpoint(row)
        print(
            f"  {key:36s} | Val MAE={row['Val_Avg_MAE_W']:7.2f} W | "
            f"Val RMSE={row['Val_Avg_RMSE_W']:7.2f} W | Fit={row['Val_Fit_Time_Sec']:6.2f}s"
        )

    # 2. HistGBT 5x grid: maxDepth in {3, 5} x maxIter in {20, 50} x lr in {0.05, 0.1}
    hgb_grid = [
        {"max_depth": d, "max_iter": it, "learning_rate": lr}
        for d in [3, 5]
        for it in [20, 50]
        for lr in [0.05, 0.1]
    ]
    print("\n--- [2/2] Tuning HistGBT 5x Single-Output (scikit-learn, 32 bins) ---")
    for cfg in hgb_grid:
        key = f"sklearn_hgb|depth={cfg['max_depth']}|iter={cfg['max_iter']}|lr={cfg['learning_rate']}"
        if key in done_keys:
            print(f"  [SKIP cached] {key}")
            continue
        models, fit_times = [], []
        for k in range(5):
            t0 = time.perf_counter()
            reg = HistGradientBoostingRegressor(
                max_depth=cfg["max_depth"],
                max_iter=cfg["max_iter"],
                learning_rate=cfg["learning_rate"],
                max_bins=32,
                early_stopping=False,
                random_state=RANDOM_SEED,
            )
            reg.fit(X_inner, y_inner_raw[:, k])
            fit_times.append(time.perf_counter() - t0)
            models.append(reg)
        _, val_mae, val_rmse = evaluate_5x(models, X_val, y_val_raw)
        row = {
            "Framework": "scikit-learn",
            "Family": "HistGBT 5x",
            "Config_Key": key,
            "Params_JSON": json.dumps(cfg),
            "Val_Avg_MAE_W": round(float(np.mean(val_mae)), 2),
            "Val_Avg_RMSE_W": round(float(np.mean(val_rmse)), 2),
            "Val_RMSE_t1": round(float(val_rmse[0]), 2),
            "Val_RMSE_t2": round(float(val_rmse[1]), 2),
            "Val_RMSE_t3": round(float(val_rmse[2]), 2),
            "Val_RMSE_t4": round(float(val_rmse[3]), 2),
            "Val_RMSE_t5": round(float(val_rmse[4]), 2),
            "Val_Fit_Time_Sec": round(float(sum(fit_times)), 2),
        }
        append_checkpoint(row)
        print(
            f"  {key:44s} | Val MAE={row['Val_Avg_MAE_W']:7.2f} W | "
            f"Val RMSE={row['Val_Avg_RMSE_W']:7.2f} W | Fit={row['Val_Fit_Time_Sec']:5.2f}s"
        )

    # Select best configuration strictly by lowest Val_Avg_RMSE_W and refit on all 165 train blocks
    df_val = pd.read_csv(VAL_CSV)
    refit_rows = []
    per_h_rows = []
    selected_configs = {}

    print("\n" + "=" * 78)
    print("REFITTING VALIDATION-SELECTED SCIKIT-LEARN MODELS ON ALL 165 TRAIN BLOCKS")
    print("=" * 78)
    for family, short_tag in [("RF 5x", "rf"), ("HistGBT 5x", "hgb")]:
        sub = df_val[df_val["Family"] == family].sort_values("Val_Avg_RMSE_W", ascending=True)
        best = sub.iloc[0]
        params = json.loads(best["Params_JSON"])
        selected_configs[family] = {
            "config_key": best["Config_Key"],
            "params": params,
            "val_avg_rmse_w": float(best["Val_Avg_RMSE_W"]),
            "val_avg_mae_w": float(best["Val_Avg_MAE_W"]),
        }
        print(
            f"\nSelected {family}: {params} "
            f"(Val Avg RMSE = {best['Val_Avg_RMSE_W']:.2f} W, Val Avg MAE = {best['Val_Avg_MAE_W']:.2f} W)"
        )

        models, fit_times = [], []
        for k in range(5):
            t0 = time.perf_counter()
            if short_tag == "rf":
                reg = RandomForestRegressor(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    max_features=1.0 / 3.0,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                )
            else:
                reg = HistGradientBoostingRegressor(
                    max_depth=params["max_depth"],
                    max_iter=params["max_iter"],
                    learning_rate=params["learning_rate"],
                    max_bins=32,
                    early_stopping=False,
                    random_state=RANDOM_SEED,
                )
            reg.fit(X_train_full, y_train_full_raw[:, k])
            fit_times.append(time.perf_counter() - t0)
            models.append(reg)

        t_inf0 = time.perf_counter()
        preds_test, test_mae, test_rmse = evaluate_5x(models, X_test_full, y_test_raw)
        infer_sec = time.perf_counter() - t_inf0

        np.save(PREDS_DIR / f"tuned_sklearn_{short_tag}_preds_watts.npy", preds_test.astype(np.float32))
        joblib.dump(models, MODELS_DIR / f"tuned_sklearn_{short_tag}.joblib")

        avg_mae = float(np.mean(test_mae))
        avg_rmse = float(np.mean(test_rmse))
        total_fit = float(sum(fit_times))
        display = f"{family} Tuned (scikit-learn)"
        refit_rows.append(
            {
                "Model": display,
                "Framework": "scikit-learn",
                "Selected_Params": json.dumps(params),
                "Val_Avg_RMSE_W": float(best["Val_Avg_RMSE_W"]),
                "Test_Avg_MAE_W": round(avg_mae, 2),
                "Test_Avg_RMSE_W": round(avg_rmse, 2),
                "Test_MAE_Pct_Cap": round(avg_mae / ORLANDO_CAPACITY_WATTS * 100.0, 2),
                "Test_RMSE_Pct_Cap": round(avg_rmse / ORLANDO_CAPACITY_WATTS * 100.0, 2),
                "Test_RMSE_t1": round(float(test_rmse[0]), 2),
                "Test_RMSE_t5": round(float(test_rmse[4]), 2),
                "Refit_Train_Time_Sec": round(total_fit, 2),
                "Test_Infer_Sec": round(infer_sec, 3),
            }
        )
        for k in range(5):
            per_h_rows.append(
                {
                    "Model": display,
                    "Framework": "scikit-learn",
                    "Horizon": f"t+{k+1}",
                    "MAE_W": round(float(test_mae[k]), 2),
                    "RMSE_W": round(float(test_rmse[k]), 2),
                }
            )
        print(
            f"==> {display} Refit Test: MAE = {avg_mae:.2f} W | RMSE = {avg_rmse:.2f} W | "
            f"Refit Time = {total_fit:.2f}s"
        )

    pd.DataFrame(refit_rows).to_csv(METRICS_DIR / "tuned_sklearn_test_summary.csv", index=False)
    pd.DataFrame(per_h_rows).to_csv(METRICS_DIR / "tuned_sklearn_per_horizon.csv", index=False)
    with open(METRICS_DIR / "tuning_sklearn_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
                "split_meta": split_meta,
                "selected_configs": selected_configs,
                "refit_results": refit_rows,
                "total_tuning_fit_sec": round(float(df_val["Val_Fit_Time_Sec"].sum()), 2),
            },
            f,
            indent=2,
        )
    print("\nSaved scikit-learn tuning results, refit models, predictions, and metadata.")


if __name__ == "__main__":
    run_sklearn_tuning_and_refit()

