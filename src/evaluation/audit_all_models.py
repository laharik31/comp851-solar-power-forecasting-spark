"""
Canonical Independent Prediction Audit & Master Metrics Aggregator
Independently loads data/processed_orlando/y_test_raw_watts.npy and ALL saved
test prediction matrices in outputs/predictions/*.npy (both exploratory baselines and
validation-selected refit models), checks shapes and finiteness, recomputes exact
per-horizon MAE and RMSE (t+1..t+5), merges recorded runtimes, and exports:
- outputs/metrics/final_master_benchmark.csv
- outputs/metrics/final_per_horizon_all_models.csv
- outputs/metrics/final_regime_breakdown.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import DATA_DIR, METRICS_DIR, OUTPUTS_DIR  # noqa: E402

ORLANDO_CAPACITY_WATTS = 27600.0
PREDS_DIR = OUTPUTS_DIR / "predictions"


def load_runtimes() -> dict:
    rt = {"Persistence": 0.0}

    df_orig = pd.read_csv(METRICS_DIR / "orlando_tree_models_comparison.csv")
    for _, r in df_orig.iterrows():
        if r["Model"] == "Random Forest":
            rt["RF Multi-Output (scikit-learn)"] = float(r["Total_Train_Time_Sec"])
        elif r["Model"] == "Gradient Boosted Trees":
            rt["GBT Exact (scikit-learn)"] = float(r["Total_Train_Time_Sec"])

    df_skm = pd.read_csv(METRICS_DIR / "sklearn_matched_comparison.csv")
    for _, r in df_skm.iterrows():
        rt[r["Model"]] = float(r["Total_Train_Time_Sec"])

    df_sp = pd.read_csv(METRICS_DIR / "spark_mllib_orlando_comparison.csv")
    for _, r in df_sp.iterrows():
        rt[r["Model"]] = float(r["Total_Train_Time_Sec"])

    df_nn = pd.read_csv(METRICS_DIR / "neural_orlando_comparison.csv")
    for _, r in df_nn.iterrows():
        rt[r["Model"]] = float(r["Total_Train_Time_Sec"])

    for csv_name in ["tuned_sklearn_test_summary.csv", "tuned_spark_test_summary.csv"]:
        p = METRICS_DIR / csv_name
        if p.exists():
            df_t = pd.read_csv(p)
            for _, r in df_t.iterrows():
                rt[r["Model"]] = float(r["Refit_Train_Time_Sec"])

    return rt


def main():
    y_raw = np.load(DATA_DIR / "processed_orlando" / "y_test_raw_watts.npy").astype(np.float64)
    assert y_raw.shape == (17402, 5), f"Unexpected target shape: {y_raw.shape}"
    assert np.isfinite(y_raw).all(), "Non-finite values in y_test_raw_watts.npy"

    runtimes = load_runtimes()

    model_specs = [
        # (Display Name, Protocol, Framework, Config, Hardware, Prediction File)
        ("Persistence", "Reference", "Reference", "P_{t+k} = P_t", "CPU", "persistence_preds_watts.npy"),
        ("RF 5x Tuned (scikit-learn)", "Validation-Selected", "scikit-learn", "5x100 trees, depth 10, 1/3", "CPU (n_jobs=-1)", "tuned_sklearn_rf_preds_watts.npy"),
        ("RF 5x Tuned (Spark MLlib)", "Validation-Selected", "Apache Spark MLlib", "5x100 trees, depth 10, 1/3, 16p", "CPU (local[*])", "tuned_spark_rf_preds_watts.npy"),
        ("HistGBT 5x Tuned (scikit-learn)", "Validation-Selected", "scikit-learn", "5x50 iter, depth 5, lr 0.1, 32b", "CPU (OpenMP)", "tuned_sklearn_hgb_preds_watts.npy"),
        ("GBT 5x Tuned (Spark MLlib)", "Validation-Selected", "Apache Spark MLlib", "5x50 iter, depth 3, lr 0.1, 16p", "CPU (local[*])", "tuned_spark_gbt_preds_watts.npy"),
        ("RF Multi-Output (scikit-learn)", "Exploratory", "scikit-learn", "1x100 trees, depth 12", "CPU (n_jobs=-1)", "sklearn_rf_multi_preds_watts.npy"),
        ("GBT Exact (scikit-learn)", "Exploratory", "scikit-learn", "5x50 iter, depth 5, exact", "CPU (1-thread)", "sklearn_gbt_exact_preds_watts.npy"),
        ("GBT (Spark MLlib)", "Exploratory", "Apache Spark MLlib", "5x50 iter, depth 5, lr 0.1, 32p", "CPU (local[*])", "spark_gbt_preds_watts.npy"),
        ("MLP (PyTorch)", "Block-Validated", "PyTorch", "120 units (43,925 params)", "Apple Silicon MPS", "neural_mlp_preds_watts.npy"),
        ("SimpleRNN (PyTorch)", "Block-Validated", "PyTorch", "120 units (15,605 params)", "Apple Silicon MPS", "neural_rnn_preds_watts.npy"),
        ("LSTM (PyTorch)", "Block-Validated", "PyTorch", "120 units (60,605 params)", "Apple Silicon MPS", "neural_lstm_preds_watts.npy"),
    ]

    p_persist = np.load(PREDS_DIR / "persistence_preds_watts.npy").astype(np.float64)
    max_ramp = np.max(np.abs(y_raw - p_persist), axis=1)
    ramp_threshold = float(np.median(max_ramp))
    steady_mask = max_ramp <= ramp_threshold
    transient_mask = max_ramp > ramp_threshold

    master_rows, per_h_rows, regime_rows = [], [], []

    print("=" * 94)
    print(f"INDEPENDENT AUDIT OF ALL {len(model_specs)} MODELS (17,402 TEST WINDOWS x 5 HORIZONS)")
    print("=" * 94)
    for name, protocol, framework, config, hardware, fname in model_specs:
        preds = np.load(PREDS_DIR / fname).astype(np.float64)
        assert preds.shape == y_raw.shape, f"{name}: shape {preds.shape} != {y_raw.shape}"
        assert np.isfinite(preds).all(), f"{name}: non-finite predictions!"

        err = y_raw - preds
        mae_h = np.mean(np.abs(err), axis=0)
        rmse_h = np.sqrt(np.mean(err ** 2, axis=0))
        avg_mae = float(np.mean(mae_h))
        avg_rmse = float(np.mean(rmse_h))
        fit_sec = runtimes[name]

        master_rows.append(
            {
                "Model": name,
                "Protocol": protocol,
                "Framework": framework,
                "Configuration": config,
                "Hardware": hardware,
                "Avg_MAE_W": round(avg_mae, 2),
                "Avg_RMSE_W": round(avg_rmse, 2),
                "MAE_Pct_Cap": round(avg_mae / ORLANDO_CAPACITY_WATTS * 100.0, 2),
                "RMSE_Pct_Cap": round(avg_rmse / ORLANDO_CAPACITY_WATTS * 100.0, 2),
                "MAE_t1_W": round(float(mae_h[0]), 2),
                "MAE_t5_W": round(float(mae_h[4]), 2),
                "RMSE_t1_W": round(float(rmse_h[0]), 2),
                "RMSE_t5_W": round(float(rmse_h[4]), 2),
                "Train_Time_Sec": round(fit_sec, 2),
            }
        )
        for k in range(5):
            per_h_rows.append(
                {
                    "Model": name,
                    "Protocol": protocol,
                    "Framework": framework,
                    "Horizon": f"t+{k+1}",
                    "MAE_W": round(float(mae_h[k]), 2),
                    "RMSE_W": round(float(rmse_h[k]), 2),
                }
            )
        for reg_name, mask in [("Steady (<= median ramp)", steady_mask), ("Transient (> median ramp)", transient_mask)]:
            e_sub = err[mask]
            r_mae = float(np.mean(np.abs(e_sub)))
            r_rmse = float(np.mean(np.sqrt(np.mean(e_sub ** 2, axis=0))))
            regime_rows.append(
                {
                    "Model": name,
                    "Protocol": protocol,
                    "Regime": reg_name,
                    "Samples": int(mask.sum()),
                    "Median_Ramp_Threshold_W": round(ramp_threshold, 2),
                    "Avg_MAE_W": round(r_mae, 2),
                    "Avg_RMSE_W": round(r_rmse, 2),
                }
            )
        print(
            f"  {name:34s} [{protocol:19s}] | MAE={avg_mae:7.2f} W | RMSE={avg_rmse:7.2f} W | Train={fit_sec:7.2f}s"
        )

    pd.DataFrame(master_rows).to_csv(METRICS_DIR / "final_master_benchmark.csv", index=False)
    pd.DataFrame(per_h_rows).to_csv(METRICS_DIR / "final_per_horizon_all_models.csv", index=False)
    pd.DataFrame(regime_rows).to_csv(METRICS_DIR / "final_regime_breakdown.csv", index=False)
    print("=" * 94)
    print(f"Median 5-min ramp threshold: {ramp_threshold:.2f} W | Exported canonical CSVs.")


if __name__ == "__main__":
    main()
