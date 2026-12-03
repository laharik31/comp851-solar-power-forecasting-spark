"""Generate report figures for the midterm report from real Orlando artifacts.

Reads  : outputs/metrics/orlando_per_horizon_metrics.csv
Writes : report/figures/figure1_pipeline_flowchart.png
         report/figures/figure2_horizon_error.png

No value in these figures is typed by hand except the pipeline counts in the
flowchart, which come from the audited preprocessing run (see report text).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "outputs" / "metrics" / "orlando_per_horizon_metrics.csv"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

GREEN, AMBER, GREY = "#2e7d4f", "#d99a1e", "#8a8f98"


def horizon_figure() -> None:
    df = pd.read_csv(CSV)
    style = {
        "Persistence": ("Persistence", "#444444", "o", "-"),
        "Random Forest (scikit-learn)": ("RF (scikit-learn)", "#1f6fb2", "s", "--"),
        "GBT (scikit-learn)": ("GBT (scikit-learn)", "#c0392b", "^", ":"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, col, title in zip(axes, ["MAE_W", "RMSE_W"], ["(a) MAE", "(b) RMSE"]):
        for model, (label, color, marker, ls) in style.items():
            d = df[df.Model == model]
            ax.plot(d.Horizon, d[col], label=label, color=color, marker=marker,
                    linestyle=ls, linewidth=1.6, markersize=4.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Forecast horizon", fontsize=8)
        ax.set_ylabel("Error (W)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figure2_horizon_error.png", dpi=300)
    plt.close(fig)


def box(ax, x, y, w, h, text, color, dashed=False, fs=6.6):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=1.4, edgecolor=color, facecolor=color + "22",
        linestyle="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.1))


def flowchart() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Row 1: data preparation (Pandas / NumPy; measured)
    w, h, y = 0.135, 0.3, 0.64
    step = 0.173
    xs = [i * step for i in range(6)]
    texts = [
        "1. Raw FPV\nOrlando CSV\n949,980 rows",
        "2. Cleaning\n(daylight, valid\npower) \n108,607 rows",
        "3. Contiguous\nblocks ($\\geq$125 min)\n207 blocks",
        "4. Block-based\nchrono. split\n165 / 42 blocks",
        "5. 120-min windows\n360 features,\n5 targets",
        "6. Train/test\n49,393 / 17,402\nTrain-only scaling",
    ]
    for x, t in zip(xs, texts):
        box(ax, x, y, w, h, t, GREEN, fs=6.0)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, a + w + 0.006, y + h / 2, b - 0.006, y + h / 2)
    # Row 2: models
    y2, h2 = 0.2, 0.25
    box(ax, 0.0, y2, 0.2, h2, "Persistence\n(measured)", GREEN, fs=6.4)
    box(ax, 0.22, y2, 0.22, h2, "scikit-learn\nRF / GBT\n(measured)", GREEN, fs=6.4)
    box(ax, 0.46, y2, 0.22, h2, "Spark MLlib RF / GBT\n(recorded, not yet\nreproduced)", AMBER, fs=6.4)
    box(ax, 0.70, y2, 0.285, h2, "MLP / RNN / LSTM\n+ Spark scalability\n(future work)", GREY, dashed=True, fs=6.4)
    arrow(ax, xs[-1] + w / 2, y - 0.008, xs[-1] + w / 2 - 0.12, y2 + h2 + 0.008)
    ax.text(0.5, 0.075, "7. Evaluation: MAE and RMSE per horizon ($t{+}1$ to $t{+}5$), training time",
            ha="center", fontsize=7)
    ax.text(0.5, 0.0,
            "PySpark preprocessing (rows 1-6): implemented, untested.   "
            "Green = measured   Amber = recorded only   Grey dashed = future work",
            ha="center", fontsize=6.2, color="#333333")
    fig.savefig(OUT / "figure1_pipeline_flowchart.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    horizon_figure()
    flowchart()
    print("wrote", OUT)
