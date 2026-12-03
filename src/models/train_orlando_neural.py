"""
Neural Network Architectural Replication of Andrade et al. (2023) on Orlando FPV
Trains MLP, SimpleRNN, and LSTM on the exact same held-out Orlando test split
(17,402 test windows across 42 contiguous blocks) using PyTorch with automatic MPS/CPU selection.

Leakage-free protocol:
- Block-separated chronological 80/20 train/validation split across the 165 training blocks:
  first 132 contiguous blocks for optimization, final 33 contiguous blocks for early stopping
  and LR scheduling (zero overlapping observations across the train/validation boundary).
- MinMaxScaler fitted strictly on the 132 inner-training blocks only (no validation or test
  statistics contribute to scaling parameters).
- Architecture & training hyperparameters matched to reference/solar_power_forecasting/ai/training.py:
  * Hidden capacity: 120 units (MLP: 360->120->5; RNN: 3->120->5; LSTM: 3->120->5)
  * Optimizer: Adam (lr=1e-3), MSE loss, batch_size=512, max_epochs=128
  * ReduceLROnPlateau(factor=0.2, patience=15, min_lr=1e-7),
    EarlyStopping(patience=30, min_delta=1e-8), restore best val_loss checkpoint
- Evaluation: unscaled Watts against y_test_raw_watts.npy across horizons t+1..t+5.
"""
import argparse
import copy
import json
import os
import platform
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import DATA_DIR, INPUT_STEPS, METRICS_DIR, MODELS_DIR, OUTPUTS_DIR, OUTPUT_STEPS, RANDOM_SEED, TEST_SIZE  # noqa: E402
from src.preprocessing.fpv_orlando_loader import load_and_clean_orlando_telemetry  # noqa: E402

ORLANDO_CAPACITY_WATTS = 27600.0
PROCESSED_DIR = DATA_DIR / "processed_orlando"
PREDS_DIR = OUTPUTS_DIR / "predictions"
NEURAL_MODELS_DIR = MODELS_DIR / "neural"


def set_deterministic_seed(seed: int = RANDOM_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_block_separated_train_val_test():
    """
    Reconstructs raw training/test arrays, splits the 165 training blocks strictly at the
    contiguous block boundary (132 inner-train / 33 val blocks), verifies zero temporal
    overlap between inner-train and validation observations, and fits MinMaxScalers
    strictly on inner-train.
    """
    X_train_all = np.load(PROCESSED_DIR / "X_train.npy")
    y_train_all = np.load(PROCESSED_DIR / "y_train.npy")
    X_test_all = np.load(PROCESSED_DIR / "X_test.npy")
    y_test_raw = np.load(PROCESSED_DIR / "y_test_raw_watts.npy")
    scaler_X_full = joblib.load(MODELS_DIR / "scalers_orlando" / "scaler_X.joblib")
    scaler_y_full = joblib.load(MODELS_DIR / "scalers_orlando" / "scaler_y.joblib")

    X_train_raw = scaler_X_full.inverse_transform(X_train_all)
    y_train_raw = scaler_y_full.inverse_transform(y_train_all)
    X_test_raw = scaler_X_full.inverse_transform(X_test_all)

    # Derive exact contiguous block membership via Pandas (avoids pyarrow+torch dylib conflict)
    df_clean = load_and_clean_orlando_telemetry()
    required_len = INPUT_STEPS + OUTPUT_STEPS
    time_diff = df_clean["TIMESTAMP"].diff().dt.total_seconds() / 60.0
    df_clean["block_id"] = (time_diff != 1.0).cumsum()
    valid_blocks = [
        df_clean[df_clean["block_id"] == b]
        for b in df_clean["block_id"].unique()
        if len(df_clean[df_clean["block_id"] == b]) >= required_len
    ]
    n_train_blocks = int(len(valid_blocks) * (1.0 - TEST_SIZE))  # 165 train blocks
    train_blocks = valid_blocks[:n_train_blocks]
    n_inner_blocks = int(n_train_blocks * 0.8)  # 132 inner-train / 33 val blocks
    inner_blocks = train_blocks[:n_inner_blocks]
    val_blocks = train_blocks[n_inner_blocks:]

    n_inner_windows = sum(len(b) - required_len + 1 for b in inner_blocks)
    n_val_windows = sum(len(b) - required_len + 1 for b in val_blocks)
    assert n_inner_windows + n_val_windows == len(X_train_raw), (
        f"Block window count ({n_inner_windows + n_val_windows}) != X_train ({len(X_train_raw)})"
    )

    # Verify zero observation overlap across inner-train / validation boundary
    last_inner_obs = inner_blocks[-1]["TIMESTAMP"].max()
    first_val_obs = val_blocks[0]["TIMESTAMP"].min()
    obs_gap_hours = (first_val_obs - last_inner_obs).total_seconds() / 3600.0
    assert obs_gap_hours > 0, f"Overlap across inner-train/val boundary: {obs_gap_hours:.2f}h"

    inner_mask = np.zeros(len(X_train_raw), dtype=bool)
    inner_mask[:n_inner_windows] = True
    val_mask = ~inner_mask

    # Fit MinMax scalers strictly on inner-train blocks only (pure NumPy, avoids OpenMP conflict)
    x_min = X_train_raw[inner_mask].min(axis=0)
    x_range = np.where((X_train_raw[inner_mask].max(axis=0) - x_min) == 0, 1.0, X_train_raw[inner_mask].max(axis=0) - x_min)
    y_min = y_train_raw[inner_mask].min(axis=0)
    y_range = np.where((y_train_raw[inner_mask].max(axis=0) - y_min) == 0, 1.0, y_train_raw[inner_mask].max(axis=0) - y_min)

    X_tr = ((X_train_raw[inner_mask] - x_min) / x_range).astype(np.float32)
    y_tr = ((y_train_raw[inner_mask] - y_min) / y_range).astype(np.float32)
    X_va = ((X_train_raw[val_mask] - x_min) / x_range).astype(np.float32)
    y_va = ((y_train_raw[val_mask] - y_min) / y_range).astype(np.float32)
    X_te = ((X_test_raw - x_min) / x_range).astype(np.float32)

    class _SimpleMinMax:
        def __init__(self, vmin, vrange):
            self.vmin = vmin
            self.vrange = vrange
        def inverse_transform(self, arr):
            return arr * self.vrange + self.vmin

    inner_scaler_y = _SimpleMinMax(y_min, y_range)

    split_info = {
        "total_train_blocks": n_train_blocks,
        "inner_train_blocks": n_inner_blocks,
        "val_blocks": len(val_blocks),
        "inner_train_windows": int(n_inner_windows),
        "val_windows": int(n_val_windows),
        "test_windows": int(len(X_te)),
        "inner_train_val_obs_boundary_gap_hours": round(float(obs_gap_hours), 2),
        "scalers_fitted_on": "inner_train_blocks_only (132 blocks)",
    }
    return X_tr, y_tr, X_va, y_va, X_te, y_test_raw, inner_scaler_y, split_info


class PVMLP(nn.Module):
    def __init__(self, input_dim: int = 360, hidden_units: int = 120, output_steps: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, output_steps),
        )

    def forward(self, x):
        return self.net(x)


class PVRNN(nn.Module):
    def __init__(self, input_channels: int = 3, hidden_units: int = 120, output_steps: int = 5):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_channels,
            hidden_size=hidden_units,
            nonlinearity="tanh",
            batch_first=True,
        )
        self.head = nn.Linear(hidden_units, output_steps)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


class PVLSTM(nn.Module):
    def __init__(self, input_channels: int = 3, hidden_units: int = 120, output_steps: int = 5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_channels,
            hidden_size=hidden_units,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_units, output_steps)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def build_model(arch: str, hidden_units: int = 120) -> nn.Module:
    if arch == "mlp":
        return PVMLP(input_dim=INPUT_STEPS * 3, hidden_units=hidden_units, output_steps=OUTPUT_STEPS)
    if arch == "rnn":
        return PVRNN(input_channels=3, hidden_units=hidden_units, output_steps=OUTPUT_STEPS)
    if arch == "lstm":
        return PVLSTM(input_channels=3, hidden_units=hidden_units, output_steps=OUTPUT_STEPS)
    raise ValueError(f"Unknown architecture: {arch}")


def train_single_architecture(
    arch: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_test_raw: np.ndarray,
    scaler_y,
    device: torch.device,
    hidden_units: int = 120,
    batch_size: int = 512,
    max_epochs: int = 128,
    patience: int = 30,
    lr_patience: int = 15,
    lr: float = 1e-3,
):
    set_deterministic_seed(RANDOM_SEED)
    display_map = {
        "mlp": "MLP (PyTorch)",
        "rnn": "SimpleRNN (PyTorch)",
        "lstm": "LSTM (PyTorch)",
    }
    display_name = display_map[arch]

    if arch in ("rnn", "lstm"):
        X_tr_in = X_tr.reshape(-1, INPUT_STEPS, 3)
        X_va_in = X_va.reshape(-1, INPUT_STEPS, 3)
        X_te_in = X_te.reshape(-1, INPUT_STEPS, 3)
        assert np.allclose(X_te_in[:, -1, 2], X_te[:, -1]), "Sequence reshape alignment failed!"
    else:
        X_tr_in, X_va_in, X_te_in = X_tr, X_va, X_te

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_in), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va_in), torch.from_numpy(y_va)),
        batch_size=1024,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_te_in)),
        batch_size=1024,
        shuffle=False,
    )

    model = build_model(arch, hidden_units=hidden_units).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.2, patience=lr_patience, min_lr=1e-7
    )

    print(f"\n--- Training {display_name} | params={param_count:,} | device={device} ---")
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0
    history = []

    if device.type == "mps":
        torch.mps.synchronize()
    t_train0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        n_tr = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(xb)
            n_tr += len(xb)
        train_loss = train_loss_sum / n_tr

        model.eval()
        val_loss_sum = 0.0
        n_va = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = criterion(model(xb), yb)
                val_loss_sum += loss.item() * len(xb)
                n_va += len(xb)
        val_loss = val_loss_sum / n_va
        scheduler.step(val_loss)

        if device.type == "mps":
            torch.mps.synchronize()
        ep_sec = time.perf_counter() - t_ep0
        history.append(
            {
                "epoch": epoch,
                "train_mse": round(train_loss, 7),
                "val_mse": round(val_loss, 7),
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_sec": round(ep_sec, 3),
            }
        )

        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 10 == 0 or no_improve == patience or epoch == max_epochs:
            print(
                f"  Epoch {epoch:3d}/{max_epochs} | train_mse={train_loss:.6f} | "
                f"val_mse={val_loss:.6f} | best={best_val_loss:.6f} (ep {best_epoch}) | "
                f"lr={optimizer.param_groups[0]['lr']:.1e} | {ep_sec:.2f}s/ep"
            )
        if no_improve >= patience:
            print(f"  Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
            break

    if device.type == "mps":
        torch.mps.synchronize()
    total_train_sec = time.perf_counter() - t_train0
    epochs_run = len(history)
    avg_sec_per_epoch = total_train_sec / epochs_run

    # Restore best checkpoint & benchmark test inference
    model.load_state_dict(best_state)
    model.eval()
    if device.type == "mps":
        torch.mps.synchronize()
    t_inf0 = time.perf_counter()
    preds_list = []
    with torch.no_grad():
        for (xb,) in test_loader:
            preds_list.append(model(xb.to(device)).cpu().numpy())
    if device.type == "mps":
        torch.mps.synchronize()
    total_infer_sec = time.perf_counter() - t_inf0

    preds_scaled = np.vstack(preds_list)
    preds_watts = scaler_y.inverse_transform(preds_scaled).astype(np.float32)

    err = y_test_raw - preds_watts
    mae = np.mean(np.abs(err), axis=0)
    rmse = np.sqrt(np.mean(err ** 2, axis=0))
    avg_mae = float(np.mean(mae))
    avg_rmse = float(np.mean(rmse))

    NEURAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": arch,
            "hidden_units": hidden_units,
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        },
        NEURAL_MODELS_DIR / f"{arch}_orlando.pt",
    )
    np.save(PREDS_DIR / f"neural_{arch}_preds_watts.npy", preds_watts)

    summary = {
        "Model": display_name,
        "Framework": f"PyTorch ({device.type})",
        "Params": param_count,
        "Epochs_Run": epochs_run,
        "Best_Epoch": best_epoch,
        "Sec_Per_Epoch": round(avg_sec_per_epoch, 3),
        "Avg_MAE_Watts": round(avg_mae, 2),
        "Avg_RMSE_Watts": round(avg_rmse, 2),
        "MAE_Percent_Capacity": round(avg_mae / ORLANDO_CAPACITY_WATTS * 100.0, 2),
        "RMSE_Percent_Capacity": round(avg_rmse / ORLANDO_CAPACITY_WATTS * 100.0, 2),
        "MAE_t1": round(float(mae[0]), 2),
        "MAE_t5": round(float(mae[4]), 2),
        "RMSE_t1": round(float(rmse[0]), 2),
        "RMSE_t5": round(float(rmse[4]), 2),
        "Total_Train_Time_Sec": round(total_train_sec, 2),
        "Total_Eval_Time_Sec": round(total_infer_sec, 3),
        "Inference_Latency_ms_per_sample": round((total_infer_sec / len(y_test_raw)) * 1000.0, 4),
    }
    per_h = [
        {
            "Model": display_name,
            "Horizon": f"t+{k+1}",
            "MAE_W": round(float(mae[k]), 2),
            "RMSE_W": round(float(rmse[k]), 2),
        }
        for k in range(5)
    ]
    print(
        f"==> {display_name}: Avg MAE = {avg_mae:.2f} W | Avg RMSE = {avg_rmse:.2f} W | "
        f"Train = {total_train_sec:.2f}s ({epochs_run} ep, {avg_sec_per_epoch:.2f}s/ep)"
    )
    return summary, per_h, history


def main():
    parser = argparse.ArgumentParser(description="Train MLP, RNN, and LSTM on Orlando FPV")
    parser.add_argument("--archs", nargs="+", choices=["mlp", "rnn", "lstm"], default=["mlp", "rnn", "lstm"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--hidden-units", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-epochs", type=int, default=128)
    parser.add_argument("--patience", type=int, default=30)
    args = parser.parse_args()

    device = select_device(args.device)
    X_tr, y_tr, X_va, y_va, X_te, y_test_raw, inner_scaler_y, split_info = (
        build_block_separated_train_val_test()
    )

    print("=" * 72)
    print(f"Orlando FPV Neural Baselines (PyTorch {torch.__version__}, device={device})")
    print(
        f"Block-separated train/val: {split_info['inner_train_windows']:,} train "
        f"({split_info['inner_train_blocks']} blocks) | {split_info['val_windows']:,} val "
        f"({split_info['val_blocks']} blocks) | gap = {split_info['inner_train_val_obs_boundary_gap_hours']}h"
    )
    print("=" * 72)

    summary_rows, per_horizon_rows, histories = [], [], {}
    for arch in args.archs:
        s, h, hist = train_single_architecture(
            arch=arch,
            X_tr=X_tr,
            y_tr=y_tr,
            X_va=X_va,
            y_va=y_va,
            X_te=X_te,
            y_test_raw=y_test_raw,
            scaler_y=inner_scaler_y,
            device=device,
            hidden_units=args.hidden_units,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            patience=args.patience,
        )
        summary_rows.append(s)
        per_horizon_rows.extend(h)
        histories[arch] = hist

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(METRICS_DIR / "neural_orlando_comparison.csv", index=False)
    pd.DataFrame(per_horizon_rows).to_csv(METRICS_DIR / "neural_per_horizon_metrics.csv", index=False)
    with open(METRICS_DIR / "neural_run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "torch_version": torch.__version__,
                "device": str(device),
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
                "split_info": split_info,
                "hidden_units": args.hidden_units,
                "batch_size": args.batch_size,
                "max_epochs": args.max_epochs,
                "patience": args.patience,
                "summary": summary_rows,
                "histories": histories,
            },
            f,
            indent=2,
        )
    print("\nSaved block-separated neural metrics, predictions, weights, and metadata.")


if __name__ == "__main__":
    main()
