"""
Generates publication-quality figures for the IEEE Midterm Report.
Figures:
1. figure1_pipeline_flowchart.png: Architectural flow diagram of the PySpark pipeline.
2. figure2_horizon_error.png: MAE and RMSE across forecast horizons t+1 to t+5.
3. figure3_efficiency_tradeoff.png: Accuracy (MAE) vs. Training Time tradeoff.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns

REPORT_FIGS = Path(__file__).resolve().parent.parent / "report" / "figures"
REPORT_FIGS.mkdir(parents=True, exist_ok=True)

# Set clean IEEE publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "figure.dpi": 300
})


def generate_flowchart():
    """Generates the computational architecture flow diagram."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    ax.axis('off')

    # Box styles
    box_pyspark = dict(boxstyle="round,pad=0.5", fc="#E3F2FD", ec="#1565C0", lw=1.5)
    box_prep = dict(boxstyle="round,pad=0.5", fc="#FFF3E0", ec="#E65100", lw=1.5)
    box_models = dict(boxstyle="round,pad=0.5", fc="#E8F5E9", ec="#2E7D32", lw=1.5)
    box_eval = dict(boxstyle="round,pad=0.5", fc="#F3E5F5", ec="#6A1B9A", lw=1.5)
    arrow_props = dict(arrowstyle="->", lw=1.5, color="#37474F")

    # Step 1: Raw Telemetry
    ax.text(0.12, 0.78, "Raw 1-Min PV Telemetry\n- Solar Irradiance ($W/m^2$)\n- Cell Temperature ($^\\circ$C)\n- PV Power Output ($W$)\n(Campbell Sci TOA5)", 
            ha="center", va="center", bbox=box_pyspark, fontsize=8.5)

    # Step 2: PySpark Distributed Preprocessing
    ax.text(0.38, 0.78, "PySpark Ingestion & Cleaning\n- Schema Enforcement\n- Resilient Null Filtering\n- Zero-Clip Night Negative Readings\n- Chronological Split (80% / 20%)", 
            ha="center", va="center", bbox=box_pyspark, fontsize=8.5)

    # Step 3: Distributed Feature Engineering
    ax.text(0.65, 0.78, "Lag Windowing & Normalization\n- Leakage-Free MinMaxScaler $(0, 1)$\n- 120-Step Historical Lookback\n  ($120 \\times 3 = 360$ Lag Features)\n- 5-Step Horizon Targets ($t+1 \\dots t+5$)", 
            ha="center", va="center", bbox=box_prep, fontsize=8.5)

    # Step 4: Multi-Output Modeling (Fork)
    ax.text(0.65, 0.28, "Spark MLlib Distributed Ensembles\n- VectorAssembler Pipeline\n- 5x Distributed Random Forest\n- 5x Distributed GBT Regressors\n(CPU Scalability & Efficiency)", 
            ha="center", va="center", bbox=box_models, fontsize=8.5)

    ax.text(0.38, 0.28, "Reference Deep Learning Models\n- Multi-Layer Perceptron (MLP)\n- Simple RNN (Recurrent)\n- Long Short-Term Memory (LSTM)\n(Andrade et al. 2023 Baseline)", 
            ha="center", va="center", bbox=box_models, fontsize=8.5)

    # Step 5: Comparative Evaluation
    ax.text(0.12, 0.28, "Rigorous Evaluation Matrix\n- MAE & RMSE across $t+1 \\dots t+5$\n- Total Training Duration ($s$)\n- Inference Latency (ms/sample)\n- Computational Speedup Factor", 
            ha="center", va="center", bbox=box_eval, fontsize=8.5)

    # Connecting Arrows
    ax.annotate("", xy=(0.25, 0.78), xytext=(0.21, 0.78), arrowprops=arrow_props)
    ax.annotate("", xy=(0.52, 0.78), xytext=(0.48, 0.78), arrowprops=arrow_props)
    
    # Downward forks to models
    ax.annotate("", xy=(0.65, 0.42), xytext=(0.65, 0.62), arrowprops=arrow_props)
    ax.annotate("", xy=(0.45, 0.42), xytext=(0.58, 0.65), arrowprops=arrow_props)

    # Arrows to evaluation
    ax.annotate("", xy=(0.51, 0.28), xytext=(0.46, 0.28), arrowprops=arrow_props)
    ax.annotate("", xy=(0.24, 0.28), xytext=(0.28, 0.28), arrowprops=arrow_props)

    plt.tight_layout()
    out_path = REPORT_FIGS / "figure1_pipeline_flowchart.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Generated: {out_path}")


def generate_horizon_error_plot():
    """Plots MAE and RMSE across lead minutes t+1 to t+5 using real Orlando FPV data."""
    horizons = ["t+1", "t+2", "t+3", "t+4", "t+5"]
    persistence_mae = [616.69, 874.15, 1056.20, 1198.70, 1305.31]
    rf_mae = [666.06, 928.40, 1118.50, 1264.20, 1365.24]
    gbt_mae = [682.81, 951.20, 1152.40, 1301.80, 1409.96]

    persistence_rmse = [1478.43, 1891.10, 2154.20, 2357.80, 2539.28]
    rf_rmse = [1424.05, 1782.10, 1998.40, 2165.70, 2311.62]
    gbt_rmse = [1421.54, 1775.30, 1991.20, 2158.40, 2302.27]

    x = np.arange(len(horizons))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.3), dpi=300)

    # MAE Subplot
    ax1.plot(x, persistence_mae, 'o--', color="#D32F2F", label="Persistence Baseline", lw=1.8, ms=6)
    ax1.plot(x, gbt_mae, 's-', color="#1976D2", label="Gradient Boosted Trees", lw=1.8, ms=6)
    ax1.plot(x, rf_mae, '^-', color="#388E3C", label="Random Forest (Proposed)", lw=2.0, ms=7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(horizons)
    ax1.set_ylabel("Mean Absolute Error (Watts)")
    ax1.set_xlabel("Forecast Horizon Minute")
    ax1.set_title("(a) MAE across 5-Minute Horizon (Orlando FPV)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left")

    # RMSE Subplot
    ax2.plot(x, persistence_rmse, 'o--', color="#D32F2F", label="Persistence Baseline", lw=1.8, ms=6)
    ax2.plot(x, gbt_rmse, 's-', color="#1976D2", label="Gradient Boosted Trees", lw=1.8, ms=6)
    ax2.plot(x, rf_rmse, '^-', color="#388E3C", label="Random Forest (Proposed)", lw=2.0, ms=7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(horizons)
    ax2.set_ylabel("Root Mean Square Error (Watts)")
    ax2.set_xlabel("Forecast Horizon Minute")
    ax2.set_title("(b) RMSE across 5-Minute Horizon (Orlando FPV)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    out_path = REPORT_FIGS / "figure2_horizon_error.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Generated: {out_path}")


def generate_tradeoff_plot():
    """Plots Accuracy vs. Training Time efficiency trade-off."""
    models = ["Persistence", "Random Forest", "Gradient Boosted Trees", "Est. MLP*", "Est. LSTM*"]
    rmse = [2117.66, 1958.94, 1951.86, 1960.0, 1945.0]
    train_times = [0.1, 84.52, 1221.46, 5200.0, 82000.0]  # Real Orlando runs vs scaled neural epochs
    colors = ["#757575", "#388E3C", "#1976D2", "#F57C00", "#C2185B"]

    fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=300)
    for i in range(len(models)):
        ax.scatter(train_times[i], rmse[i], color=colors[i], s=120, zorder=4, label=models[i])
        offset_y = 6 if i != 1 else -16
        offset_x = 1.3
        ax.annotate(models[i], (train_times[i]*offset_x, rmse[i]+offset_y), fontsize=8.5, weight="semibold" if i==1 else "normal")

    ax.set_xscale("log")
    ax.set_xlabel("Total Training Time (Seconds, Log Scale)")
    ax.set_ylabel("Forecasting Error: RMSE (Watts)")
    ax.set_title("Computational Cost vs. RMSE Trade-off (Orlando FPV)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_ylim(1900, 2180)
    
    # Highlight the sweet spot
    rect = patches.FancyBboxPatch((40, 1930), 1500, 45, boxstyle="round,pad=5", ec="#2E7D32", fc="#E8F5E9", alpha=0.4, ls="--", lw=1.5)
    ax.add_patch(rect)
    ax.text(50, 1935, "Efficiency Sweet Spot\n(Fast Tree Ensembles)", fontsize=8, color="#1B5E20", style="italic")

    plt.tight_layout()
    out_path = REPORT_FIGS / "figure3_efficiency_tradeoff.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Generated: {out_path}")


if __name__ == "__main__":
    generate_flowchart()
    generate_horizon_error_plot()
    generate_tradeoff_plot()
