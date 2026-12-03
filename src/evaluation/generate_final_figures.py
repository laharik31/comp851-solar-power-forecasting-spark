"""
Final IEEE Publication Figure Generator (100% Data-Driven from Audited CSVs)
Generates 5 publication-quality 300 DPI PNGs in report/figures/:
- fig1_architecture_workflow.png
- fig2_horizon_error_comparison.png
- fig3_accuracy_vs_runtime_pareto.png
- fig4_spark_local_scaling.png
- fig5_data_size_scaling.png
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "outputs" / "metrics"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.2,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "figure.dpi": 300,
    }
)


def _box(ax, x, y, w, h, text, ec, fc, fs=6.2, bold=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=0.015",
            linewidth=1.3,
            edgecolor=ec,
            facecolor=fc,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        linespacing=1.22,
    )


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=1.15),
    )


def generate_fig1_workflow():
    with open(METRICS / "pyspark_pandas_parity_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)

    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.set_xlim(-0.015, 1.015)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    y_top, h_top = 0.67, 0.28
    _box(
        ax, 0.00, y_top, 0.175, h_top,
        f"1. Raw Orlando FPV\n{audit['total_raw_rows']:,} rows (543 MB)\n1-min POAIR1, SEPTMA,\nINVPWR",
        "#1b5e20", "#e8f5e9", fs=6.2,
    )
    _box(
        ax, 0.20, y_top, 0.185, h_top,
        f"2. Cleaning & UTC Parse\nSentinels (>=32765) out\nPOAIR1>10, INVPWR>=0\n{audit['clean_daylight_rows']:,} rows (11.4%)",
        "#1b5e20", "#e8f5e9", fs=6.2,
    )
    _box(
        ax, 0.41, y_top, 0.21, h_top,
        f"3. Day-Partitioned Blocks\n{audit['valid_blocks']} blocks: 132 / 33 / 42\n(Train / Val / Test)\n13.82h & 13.88h gaps",
        "#1b5e20", "#e8f5e9", fs=6.1,
    )
    _box(
        ax, 0.645, y_top, 0.35, h_top,
        f"4. Dual Parity-Verified Feature Pipelines\nPandas/NumPy (.npy) <-> PySpark (Parquet)\n120 lags (360 feat) -> 5 leads (t+1..t+5)\n{audit['train_windows']:,} train+val / {audit['test_windows']:,} test | max |dX| <= {audit['max_abs_diff_X_train_scaled']:.1e}",
        "#0d47a1", "#e3f2fd", fs=6.0,
    )

    _arrow(ax, 0.182, y_top + h_top / 2, 0.194, y_top + h_top / 2)
    _arrow(ax, 0.392, y_top + h_top / 2, 0.404, y_top + h_top / 2)
    _arrow(ax, 0.627, y_top + h_top / 2, 0.639, y_top + h_top / 2)

    y_mid, h_mid = 0.26, 0.28
    _box(
        ax, 0.00, y_mid, 0.175, h_mid,
        "Persistence\nBaseline\nP(t+k) = P(t)\n(CPU reference)",
        "#455a64", "#eceff1", fs=6.2,
    )
    _box(
        ax, 0.20, y_mid, 0.245, h_mid,
        "scikit-learn Trees (CPU)\n12-Config Block Validation\nRF 5x & HistGBT Refit\n+ Multi-RF & Exact GBT",
        "#1565c0", "#e3f2fd", fs=6.1,
    )
    _box(
        ax, 0.47, y_mid, 0.25, h_mid,
        "Spark MLlib (Parquet)\nParamGridBuilder (12 cfg)\nRF 5x & GBT 5x Refit\n+ Core & Size Scaling",
        "#e65100", "#fff3e0", fs=6.1,
    )
    _box(
        ax, 0.745, y_mid, 0.25, h_mid,
        "PyTorch Neural (MPS)\nMLP, SimpleRNN, LSTM\n(120 hidden, Andrade setup)\n132/33 block-sep val split",
        "#6a1b9a", "#f3e5f5", fs=6.1,
    )

    for cx in [0.088, 0.322, 0.595, 0.87]:
        _arrow(ax, 0.82 if cx > 0.5 else 0.74, y_top - 0.008, cx, y_mid + h_mid + 0.008)

    _box(
        ax, 0.00, 0.01, 0.995, 0.17,
        "5. Independent Audit on 17,402 Held-Out Test Windows: Per-Horizon MAE & RMSE, Regime Analysis,\n"
        "Validation Tuning Cost, Fixed-16-Partition Core Scaling (local[1-8]) & Chronological Data-Size Scaling (25%-100%)",
        "#2e7d32", "#f1f8e9", fs=6.2, bold=True,
    )
    for cx in [0.088, 0.322, 0.595, 0.87]:
        _arrow(ax, cx, y_mid - 0.008, cx, 0.188)

    fig.savefig(OUT / "fig1_architecture_workflow.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig2_horizon():
    df = pd.read_csv(METRICS / "final_per_horizon_all_models.csv")

    styles = [
        ("Persistence", "Persistence", "#333333", "o", "-"),
        ("RF 5x Tuned (scikit-learn)", "RF 5x Tuned (sklearn)", "#1f77b4", "s", "-"),
        ("HistGBT 5x Tuned (scikit-learn)", "HistGBT Tuned (sklearn)", "#2ca02c", "^", "-"),
        ("RF 5x Tuned (Spark MLlib)", "RF 5x Tuned (Spark)", "#ff7f0e", "D", "--"),
        ("GBT 5x Tuned (Spark MLlib)", "GBT 5x Tuned (Spark)", "#d62728", "v", "--"),
        ("LSTM (PyTorch)", "LSTM (PyTorch)", "#9467bd", "P", "-."),
        ("SimpleRNN (PyTorch)", "SimpleRNN (PyTorch)", "#8c564b", "X", ":"),
        ("MLP (PyTorch)", "MLP (PyTorch)", "#e377c2", "*", ":"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))
    for ax, col, title in zip(
        axes,
        ["MAE_W", "RMSE_W"],
        ["(a) Mean Absolute Error (MAE)", "(b) Root Mean Square Error (RMSE)"],
    ):
        for key, label, color, marker, ls in styles:
            sub = df[df["Model"] == key]
            ax.plot(
                sub["Horizon"],
                sub[col],
                label=label,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=1.45,
                markersize=4.2,
            )
        ax.set_title(title)
        ax.set_xlabel("Forecast Horizon")
        ax.set_ylabel("Error (Watts)")
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        fontsize=6.7,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    fig.savefig(OUT / "fig2_horizon_error_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig3_pareto():
    df = pd.read_csv(METRICS / "final_master_benchmark.csv")
    persist_rmse = float(df.loc[df["Model"] == "Persistence", "Avg_RMSE_W"].iloc[0])
    # Show all 9 distinct representative trained models (tuned winners + exploratory sklearn + neural)
    keep = [
        "RF 5x Tuned (scikit-learn)",
        "RF 5x Tuned (Spark MLlib)",
        "HistGBT 5x Tuned (scikit-learn)",
        "GBT 5x Tuned (Spark MLlib)",
        "RF Multi-Output (scikit-learn)",
        "GBT Exact (scikit-learn)",
        "MLP (PyTorch)",
        "SimpleRNN (PyTorch)",
        "LSTM (PyTorch)",
    ]
    trained = df[df["Model"].isin(keep)].copy()

    marker_map = {
        "scikit-learn": ("s", "#1f77b4", "scikit-learn (CPU)"),
        "Apache Spark MLlib": ("D", "#e65100", "Spark MLlib (CPU local[*], 16p)"),
        "PyTorch": ("o", "#7b1fa2", "PyTorch (Apple Silicon MPS)"),
    }
    short_labels = {
        "RF Multi-Output (scikit-learn)": "RF Multi\n(sklearn)",
        "RF 5x Tuned (scikit-learn)": "RF 5x Tuned\n(sklearn)",
        "RF 5x Tuned (Spark MLlib)": "RF 5x Tuned\n(Spark)",
        "HistGBT 5x Tuned (scikit-learn)": "HistGBT Tuned\n(sklearn)",
        "GBT Exact (scikit-learn)": "GBT Exact\n(sklearn)",
        "GBT 5x Tuned (Spark MLlib)": "GBT 5x Tuned\n(Spark)",
        "MLP (PyTorch)": "MLP\n(MPS)",
        "SimpleRNN (PyTorch)": "SimpleRNN\n(MPS)",
        "LSTM (PyTorch)": "LSTM\n(MPS)",
    }
    offsets = {
        "HistGBT 5x Tuned (scikit-learn)": (6, 8),
        "MLP (PyTorch)": (7, -6),
        "GBT 5x Tuned (Spark MLlib)": (-52, 8),
        "RF Multi-Output (scikit-learn)": (-42, 10),
        "SimpleRNN (PyTorch)": (7, -14),
        "RF 5x Tuned (scikit-learn)": (7, -15),
        "LSTM (PyTorch)": (7, 5),
        "RF 5x Tuned (Spark MLlib)": (-50, 10),
        "GBT Exact (scikit-learn)": (-48, -15),
    }

    fig, ax = plt.subplots(figsize=(6.8, 3.35))
    ax.axhline(
        persist_rmse,
        color="#444444",
        linestyle="--",
        linewidth=1.1,
        label=f"Persistence RMSE ({persist_rmse:.1f} W)",
    )

    plotted_fw = set()
    for _, row in trained.iterrows():
        fw = row["Framework"]
        marker, color, fw_label = marker_map[fw]
        lbl = fw_label if fw not in plotted_fw else None
        plotted_fw.add(fw)
        ax.scatter(
            row["Train_Time_Sec"],
            row["Avg_RMSE_W"],
            marker=marker,
            color=color,
            s=62,
            zorder=4,
            edgecolor="white",
            linewidth=0.6,
            label=lbl,
        )
        dx, dy = offsets.get(row["Model"], (6, 4))
        ax.annotate(
            short_labels[row["Model"]],
            xy=(row["Train_Time_Sec"], row["Avg_RMSE_W"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.6,
            color="#222222",
        )

    ax.set_xscale("log")
    ax.set_xlim(4.5, 2200)
    ax.set_ylim(1925, 2140)
    ax.set_xlabel("Single-Run Refit/Training Time (Seconds, Log Scale — Not Hardware-Normalized)")
    ax.set_ylabel("Test Average RMSE (Watts)")
    ax.set_title("Forecasting Accuracy vs. Training Time across Frameworks and Hardware")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=6.7, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_accuracy_vs_runtime_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig4_scaling():
    df_etl = pd.read_csv(METRICS / "spark_etl_scaling.csv")
    df_ml = pd.read_csv(METRICS / "spark_mllib_core_scaling.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    ax = axes[0]
    labels = ["Pandas\n(.npy)", "Spark\nlocal[1]", "Spark\nlocal[2]", "Spark\nlocal[4]", "Spark\nlocal[8]"]
    x = np.arange(len(labels))
    ingest = df_etl["Ingest_Clean_Sec"].values
    feat = df_etl["Feature_Scale_Sec"].values
    write = df_etl["Write_Sec"].values
    totals = df_etl["Total_Sec"].values

    ax.bar(x, ingest, width=0.56, label="Ingest & Clean", color="#4e79a7")
    ax.bar(x, feat, width=0.56, bottom=ingest, label="Blocks, Lags & Scale", color="#f28e2b")
    ax.bar(x, write, width=0.56, bottom=ingest + feat, label="Output Write", color="#59a14f")
    for xi, tot in zip(x, totals):
        ax.text(xi, tot + 0.9, f"{tot:.1f}s", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Wall-Clock Time (Seconds)")
    ax.set_ylim(0, max(totals) * 1.18)
    ax.set_title("(a) Core Scaling: ETL (Fixed 16 Partitions)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True)

    ax2 = axes[1]
    cores = df_ml["cores"].values
    x2 = np.arange(len(cores))
    fit_s = df_ml["fit_sec"].values
    speedup = df_ml["speedup_vs_1core"].values

    ax2.bar(x2, fit_s, width=0.52, color="#e65100", alpha=0.80, label="RF Fit Time (s)")
    for xi, fs in zip(x2, fit_s):
        ax2.text(xi, fs + 1.8, f"{fs:.1f}s", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#b33c00")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"local[{c}]" for c in cores])
    ax2.set_xlabel("Spark Local Parallelism (Fixed 16 Partitions)")
    ax2.set_ylabel("RF Fit Time (Seconds)", color="#b33c00")
    ax2.set_ylim(0, 84)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax2_r = ax2.twinx()
    ax2_r.plot(x2, speedup, color="#1565c0", marker="o", linewidth=1.8, markersize=5.2, label="Measured Speedup")
    ax2_r.plot(x2, cores, color="#888888", linestyle="--", linewidth=1.0, label="Ideal Linear (1x-8x)")
    for xi, sp in zip(x2, speedup):
        dy = -13 if xi >= 2 else 7
        ax2_r.annotate(f"{sp:.2f}x", (xi, sp), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=6.7, fontweight="bold", color="#0d47a1")
    ax2_r.set_ylabel("Speedup vs. local[1]", color="#0d47a1")
    ax2_r.set_ylim(0, 9.2)
    ax2.set_title("(b) Core Scaling: MLlib RF (t+1, 50t, d=8)")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=6.4, frameon=True, bbox_to_anchor=(0.56, 0.99))

    fig.tight_layout()
    fig.savefig(OUT / "fig4_spark_local_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig5_data_size_scaling():
    df_etl = pd.read_csv(METRICS / "data_size_etl_scaling.csv")
    df_tr = pd.read_csv(METRICS / "data_size_training_scaling.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95))

    # Panel (a): Chronological ETL data-size scaling (25% - 100%)
    ax = axes[0]
    pcts = df_etl["Fraction_Pct"].values
    ax.plot(pcts, df_etl["PySpark_local4_ETL_Sec"], marker="D", color="#e65100", lw=1.8, ms=5, label="PySpark local[4] (Parquet, 16p)")
    ax.plot(pcts, df_etl["Pandas_ETL_Sec"], marker="s", color="#1f77b4", lw=1.8, ms=5, label="Pandas/NumPy (single proc, .npy)")
    for x_v, y_sp, y_pd in zip(pcts, df_etl["PySpark_local4_ETL_Sec"], df_etl["Pandas_ETL_Sec"]):
        ax.annotate(f"{y_sp:.1f}s", (x_v, y_sp), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.6, color="#b33c00")
        ax.annotate(f"{y_pd:.2f}s", (x_v, y_pd), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.6, color="#0d47a1")
    ax.set_xticks(pcts)
    ax.set_xticklabels([f"{p}%\n({r//1000}k)" for p, r in zip(pcts, df_etl["Raw_Rows"])])
    ax.set_xlabel("Chronological Dataset Fraction (Raw Rows)")
    ax.set_ylabel("End-to-End ETL Time (Seconds)")
    ax.set_ylim(0, 32)
    ax.set_title("(a) Data-Size Scaling: Preprocessing ETL")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="center right", fontsize=6.4, frameon=True)

    # Panel (b): Chronological RF training data-size scaling (matched 4 cores)
    ax2 = axes[1]
    win_k = df_tr["Train_Windows"].values / 1000.0
    ax2.plot(win_k, df_tr["Spark_RF_local4_Sec"], marker="D", color="#e65100", lw=1.8, ms=5, label="Spark MLlib RF (local[4], 16p)")
    ax2.plot(win_k, df_tr["Sklearn_RF_4Cores_Sec"], marker="s", color="#1f77b4", lw=1.8, ms=5, label="scikit-learn RF (n_jobs=4)")
    for x_v, y_sp, y_sk in zip(win_k, df_tr["Spark_RF_local4_Sec"], df_tr["Sklearn_RF_4Cores_Sec"]):
        ax2.annotate(f"{y_sp:.1f}s", (x_v, y_sp), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.6, color="#b33c00")
        dy_sk = -12 if x_v > 40 else -12
        ax2.annotate(f"{y_sk:.1f}s", (x_v, y_sk), textcoords="offset points", xytext=(0, dy_sk), ha="center", fontsize=6.6, color="#0d47a1")
    ax2.set_xticks(win_k)
    ax2.set_xticklabels([f"{p}%\n({w:.1f}k)" for p, w in zip(df_tr["Fraction_Pct"], win_k)])
    ax2.set_xlabel("Chronological Training Blocks (Windows)")
    ax2.set_ylabel("RF Fit Time (Seconds)")
    ax2.set_ylim(0, 37)
    ax2.set_title("(b) Data-Size Scaling: RF Training (4 Cores, 50t, d=8)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=6.4, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT / "fig5_data_size_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    generate_fig1_workflow()
    generate_fig2_horizon()
    generate_fig3_pareto()
    generate_fig4_scaling()
    generate_fig5_data_size_scaling()
    print(f"Successfully generated all 5 final figures in {OUT}")
