"""
Experiment 3.6: Publication-Quality Plots for Dynamic Validation Scheduling
===========================================================================
Generates 2 advisor-ready figures:
  1. fig1_dynamic_val_schedule_on_loss.png : Real 25-epoch 3D UNet Loss curve
     with validation trigger points + Wall-Clock Time comparison.
  2. fig2_end_to_end_pipeline_speedup.png : 100-epoch Time-to-Train vs Late-Phase
     Checkpoint Precision + Full Pipeline Co-Optimization Summary.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SCRIPT_DIR = Path(__file__).resolve().parent
RES_DIR = SCRIPT_DIR / "results"
PLOT_DIR = RES_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "legend.fontsize": 9.5,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})


def main():
    with open(RES_DIR / "dynamic_val_results.json") as f:
        data = json.load(f)

    trace = data["real_25_epoch_trace"]
    pol25 = data["policies_25_epochs"]
    proj100 = data["projection_100_epochs"]
    val_min = data["measured_val_sec_mean"] / 60.0

    eps = [r["epoch"] for r in trace]
    losses = [r["train_loss"] for r in trace]
    emas = [r["ema_loss"] for r in trace]

    # ── Figure 1: Real 25-Epoch Loss + Validation Triggers + Time Saved ────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    # Panel A: Real Loss Curve & Trigger Points
    ax1.plot(eps, losses, "o-", color="#90CAF9", alpha=0.65, lw=1.5, ms=4, label="Raw Train Loss")
    ax1.plot(eps, emas, "-", color="#1565C0", lw=2.8, label="EMA Train Loss (α=0.4)")

    p_prog = next(p for p in pol25 if "Progressive" in p["policy"])
    p_adap = next(p for p in pol25 if "Loss-Aware" in p["policy"])
    p_k5 = next(p for p in pol25 if "K=5" in p["policy"])

    # Shade late convergence zone
    ax1.axvspan(20.5, 25.5, color="#4CAF50", alpha=0.09, label="Late Convergence Zone (Last 20%)")

    # Plot trigger markers on EMA curve
    ema_map = {r["epoch"]: r["ema_loss"] for r in trace}
    ax1.scatter(p_prog["val_epochs"], [ema_map[e] for e in p_prog["val_epochs"]],
                c="#FF9800", s=95, marker="^", zorder=6, edgecolors="black", lw=0.7,
                label=f"Progressive Val ({p_prog['num_validations']} checks)")
    ax1.scatter(p_adap["val_epochs"], [ema_map[e] - 0.015 for e in p_adap["val_epochs"]],
                c="#2E7D32", s=95, marker="D", zorder=7, edgecolors="white", lw=0.8,
                label=f"Loss-Aware Adaptive ({p_adap['num_validations']} checks)")

    ax1.set_xlabel("Training Epoch (Real 3D UNet on KiTS19)")
    ax1.set_ylabel("Training DiceCE Loss")
    ax1.set_title("A. Real 25-Epoch Loss Curve & Dynamic Validation Points\n(Sparse Early During Rapid Drop → Dense Near Convergence)")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(loc="upper right", framealpha=0.92)
    ax1.grid(True, alpha=0.3)

    # Panel B: Wall-Clock Time Comparison (25 Epochs)
    names = ["Fixed K=1\n(Every Epoch)", "Fixed K=5\n(Static Skip)", "Progressive\n(Coarse→Fine)", "Loss-Aware\nAdaptive (Ours)"]
    hours = [p["total_time_hr"] for p in pol25]
    saved = [p["time_saved_vs_k1_pct"] for p in pol25]
    late_c = [p["late_phase_checks"] for p in pol25]
    cols = ["#D62728", "#7F8C8D", "#FF9800", "#2CA02C"]

    x = np.arange(len(pol25))
    bars = ax2.bar(x, hours, color=cols, edgecolor="white", width=0.58)
    for bar, hr, sv, lc in zip(bars, hours, saved, late_c):
        lbl = f"{hr:.2f} hr"
        if sv > 0:
            lbl += f"\n(-{sv:.0f}% time)"
        lbl += f"\n[{lc}/5 late checks]"
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Total Wall-Clock Time (Hours)")
    ax2.set_title(f"B. Total Training + Validation Time (25 Epochs)\n(Measured 41-Case 3D Val = {val_min:.1f} min/eval)")
    ax2.set_ylim(0, max(hours) * 1.32)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Fig 1: Dynamic Validation Scheduling on Real 25-Epoch 3D UNet Training Trace (Stateful Flag Minato 4W)",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    out1 = PLOT_DIR / "fig1_dynamic_val_schedule_on_loss.png"
    fig.savefig(out1)
    plt.close(fig)
    print(f"Saved {out1}")

    # ── Figure 2: 100-Epoch Trade-off & Full-Stack Co-Optimization ─────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    # Panel A: 100-Epoch Time vs Late-Phase Precision
    p_names = ["Fixed K=1\n(Every Epoch)", "Fixed K=5\n(Static Skip)", "Progressive\n(10→5→2)", "Progressive-Dense\n(10→5→1)"]
    p_hrs = [p["total_time_hr"] for p in proj100]
    p_late = [p["late_20_epoch_checks"] for p in proj100]
    p_saved = [p["time_saved_vs_k1_pct"] for p in proj100]
    p_cols = ["#D62728", "#7F8C8D", "#FF9800", "#2CA02C"]

    x = np.arange(len(proj100))
    bars = ax1.bar(x, p_hrs, color=p_cols, edgecolor="white", width=0.55)
    for bar, hr, sv, lc in zip(bars, p_hrs, p_saved, p_late):
        txt = f"{hr:.1f} hr"
        if sv > 0:
            txt += f" (-{sv:.0f}%)"
        txt += f"\nLate20: {lc}/20 checks"
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35,
                 txt, ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax1.annotate(
        "Same ~3.4 hr as K=5,\nbut 2.5× higher late-phase\ncheckpoint precision!",
        xy=(2, p_hrs[2] + 1.8), xytext=(1.4, 11.0),
        fontsize=9.2, fontweight="bold", color="#E65100",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF3E0", edgecolor="#FF9800"),
        arrowprops=dict(arrowstyle="->", color="#E65100", lw=1.5),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(p_names)
    ax1.set_ylabel("Total Wall-Clock Time (Hours)")
    ax1.set_title("A. 100-Epoch Medical Training Projection\n(Cutting Validation Overhead Without Missing Late Peaks)")
    ax1.set_ylim(0, max(p_hrs) * 1.25)
    ax1.grid(axis="y", alpha=0.3)

    # Panel B: Full-Stack Optimization Impact (Training Phase vs Validation Phase)
    stages = [
        "1. PyTorch\nBaseline\n(4W, K=1)",
        "2. Minato\nOriginal\n(4W, K=1)",
        "3. + Stateful\nFlag Routing\n(4W, K=1)",
        "4. + Dynamic\nValidation\n(Full Stack!)",
    ]
    # Measured 100-epoch training phase (min) + validation phase (min)
    # PyTorch 4W = 3.25 img/s -> 38/3.25 = 11.69s/ep -> 19.5 min train
    # Minato Fixed 2s 4W = 13.70 img/s -> 38/13.70 = 2.77s/ep -> 4.6 min train
    # Stateful Flag 4W (steady) = 17.97 img/s -> 38/17.97 = 2.11s/ep -> 3.5 min train
    # Validation: 100 vals = 968 min vs Progressive (21 vals) = 203.3 min
    train_hr = np.array([19.5, 4.6, 3.5, 3.5]) / 60.0
    val_hr = np.array([100 * val_min, 100 * val_min, 100 * val_min, 21 * val_min]) / 60.0

    x2 = np.arange(len(stages))
    ax2.bar(x2, train_hr, color="#1976D2", edgecolor="white", width=0.55, label="Training Phase (DataLoader + GPU)")
    ax2.bar(x2, val_hr, bottom=train_hr, color="#EF5350", edgecolor="white", width=0.55, label="Validation Phase (3D Sliding Window)")

    totals = train_hr + val_hr
    for i, (tr, va, tot) in enumerate(zip(train_hr, val_hr, totals)):
        ax2.text(i, tot + 0.35, f"{tot:.2f} hr\n(Train: {tr*60:.1f}m)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax2.annotate(
        "Amdahl's Law Insight:\nOptimizing DataLoader alone cuts\ntrain 19.5m→3.5m (5.6× faster!),\nbut Co-Optimizing Validation\ncuts total time 16.5→3.4 hr (4.8×)!",
        xy=(3, totals[3] + 1.5), xytext=(0.6, 9.5),
        fontsize=8.8, fontweight="bold", color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#E8F5E9", edgecolor="#2E7D32"),
        arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=1.5),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages)
    ax2.set_ylabel("Total End-to-End Time (Hours)")
    ax2.set_title("B. Full-Stack End-to-End Speedup (100 Epochs)\n(Why DataLoader + Validation Co-Optimization Matters)")
    ax2.set_ylim(0, max(totals) * 1.25)
    ax2.legend(loc="upper right", framealpha=0.92)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Fig 2: End-to-End 3D Medical Training Optimization — Stateful Flag Routing + Dynamic Validation",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    out2 = PLOT_DIR / "fig2_end_to_end_pipeline_speedup.png"
    fig.savefig(out2)
    plt.close(fig)
    print(f"Saved {out2}")


if __name__ == "__main__":
    main()
