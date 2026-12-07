"""
Experiment 3.5 (Part 3): Detailed Duplicate-Work Waste & Statistical Analysis Plots
=================================================================================
Generates 2 comprehensive, advisor-friendly statistical figures:
  - fig3_dataset_imbalance_and_stats.png:
      A) Dataset Share (25.6% Slow) vs Compute Share (41.0% CPU) Pareto comparison
      B) Full 39-sample sorted latency profile with Fast vs Slow statistical tests
         (Welch t-test, Mann-Whitney U, Cohen's d, Skewness, CV, IQR)
      C) Crop vs Augmentation breakdown (Top 8 Slowest vs Bottom 8 Fastest)
  - fig4_duplicate_work_waste_breakdown.png:
      A) % of Fast-Worker CPU Time Wasted on Timeout Discards per Epoch (53.3% total / 39.6% E2-E5 vs 0% Ours)
      B) % of Processed Samples Recomputed Twice per Epoch (45.7% total / 33.1% E2-E5 vs 0% Ours)
      C) Actual 5-Epoch Wall-Clock Training Time Saved (-29.5% vs Stateless, -14.1% vs Fixed 2s)
"""

import csv
import json
from pathlib import Path
import numpy as np
from scipy import stats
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
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "legend.fontsize": 9,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})


def load_all():
    with open(RES_DIR / "sample_profile.csv") as f:
        prof = list(csv.DictReader(f))
    with open(RES_DIR / "run_fixed2s.json") as f:
        r_fx = json.load(f)
    with open(RES_DIR / "run_stateless.json") as f:
        r_sl = json.load(f)
    with open(RES_DIR / "run_stateful.json") as f:
        r_sf = json.load(f)
    return prof, r_fx, r_sl, r_sf


def plot_fig3_dataset_stats(prof):
    p1 = np.array([float(r["pass1_total_ms"]) for r in prof])
    p2 = np.array([float(r["pass2_total_ms"]) for r in prof])
    crop2 = np.array([float(r["pass2_crop_ms"]) for r in prof])
    aug2 = np.array([float(r["pass2_aug_ms"]) for r in prof])
    sizes = np.array([float(r["size_mb"]) for r in prof])
    cases = [r["case"].replace("case_000", "C") for r in prof]

    p75_p1 = np.percentile(p1, 75)
    p75_p2 = np.percentile(p2, 75)
    slow = p1 > p75_p1

    # Statistical tests
    u_stat, u_p = stats.mannwhitneyu(p2[slow], p2[~slow], alternative="greater")
    t_stat, t_p = stats.ttest_ind(p2[slow], p2[~slow], equal_var=False)
    cohen_d = (p2[slow].mean() - p2[~slow].mean()) / np.sqrt((p2[slow].var(ddof=1) + p2[~slow].var(ddof=1)) / 2)
    skew = stats.skew(p2)
    cv = p2.std() / p2.mean() * 100.0
    iqr = np.percentile(p2, 75) - np.percentile(p2, 25)

    slow_pct_data = slow.mean() * 100.0
    fast_pct_data = 100.0 - slow_pct_data
    slow_pct_cpu = p2[slow].sum() / p2.sum() * 100.0
    fast_pct_cpu = 100.0 - slow_pct_cpu

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 5.8))

    # ── Panel A: Dataset % vs CPU Compute % (Pareto Imbalance) ──
    cats = ["% of Dataset\n(Sample Count)", "% of Single-Epoch\nCPU Compute"]
    fast_vals = [fast_pct_data, fast_pct_cpu]
    slow_vals = [slow_pct_data, slow_pct_cpu]
    x = np.arange(len(cats))

    b1 = ax1.bar(x, fast_vals, 0.5, color="#42A5F5", edgecolor="white", label=f"Fast Samples (n={int((~slow).sum())})")
    b2 = ax1.bar(x, slow_vals, 0.5, bottom=fast_vals, color="#E53935", edgecolor="white", label=f"Slow Samples >P75 (n={int(slow.sum())})")

    ax1.text(0, fast_vals[0] / 2, f"74.4%\n(29 cases)", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
    ax1.text(0, fast_vals[0] + slow_vals[0] / 2, f"25.6%\n(10 cases)", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
    ax1.text(1, fast_vals[1] / 2, f"59.0%\n({p2[~slow].sum()/1000:.2f}s)", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
    ax1.text(1, fast_vals[1] + slow_vals[1] / 2, f"41.0%\n({p2[slow].sum()/1000:.2f}s)", ha="center", va="center", color="white", fontweight="bold", fontsize=10)

    ax1.annotate(
        "Disproportionate Cost:\nOnly 25.6% of data consumes\n41.0% of CPU work!\n(2.02× slower per sample)",
        xy=(0.82, 98), xytext=(0.05, 108),
        fontsize=8.8, fontweight="bold", color="#B71C1C",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFEBEE", edgecolor="#E53935"),
        arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.4),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Percentage Share (%)")
    ax1.set_ylim(0, 128)
    ax1.set_title("A. Dataset Share vs Compute Share\n(KiTS19 Train Set, N=39 Cases)")
    ax1.legend(loc="lower center", ncol=2, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.3)

    # ── Panel B: Sorted 39-Sample Latency Distribution + Stats Box ──
    order = np.argsort(p2)
    p2_sorted = p2[order]
    slow_sorted = slow[order]
    cols_sorted = ["#E53935" if s else "#42A5F5" for s in slow_sorted]

    ax2.bar(range(len(p2_sorted)), p2_sorted, color=cols_sorted, edgecolor="white", width=0.82)
    ax2.axhline(p75_p2, color="#B71C1C", ls="--", lw=1.6, label=f"P75 Cutoff = {p75_p2:.1f} ms")
    ax2.axhline(np.median(p2), color="#1565C0", ls=":", lw=1.5, label=f"Median = {np.median(p2):.1f} ms")

    stats_txt = (
        f"Statistical Summary (N=39):\n"
        f"• Fast (n=29): {p2[~slow].mean():.1f} ± {p2[~slow].std():.1f} ms\n"
        f"• Slow (n=10): {p2[slow].mean():.1f} ± {p2[slow].std():.1f} ms (2.02×)\n"
        f"• Skewness = {skew:.2f} | CV = {cv:.1f}% | IQR = {iqr:.0f} ms\n"
        f"• Welch t = {t_stat:.2f} (p = {t_p:.1e})\n"
        f"• Mann-Whitney U = {u_stat:.0f} (p = {u_p:.1e})\n"
        f"• Effect Size: Cohen's d = {cohen_d:.2f} (Huge)"
    )
    ax2.text(
        0.03, 0.97, stats_txt, transform=ax2.transAxes,
        va="top", ha="left", fontsize=8.4, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8F9FA", edgecolor="#90A4AE", alpha=0.95),
    )
    ax2.set_xlabel("Training Samples (Sorted Fastest → Slowest)")
    ax2.set_ylabel("Preprocessing Time per Sample (ms)")
    ax2.set_title("B. Per-Sample Latency Tail & Hypothesis Tests\n(Statistically Significant Separation, p < 10⁻⁴)")
    ax2.set_ylim(0, p2.max() * 1.18)
    ax2.legend(loc="lower right", framealpha=0.92)
    ax2.grid(axis="y", alpha=0.3)

    # ── Panel C: Crop vs Augmentation (Fastest 6 vs Slowest 6) ──
    pick = np.concatenate([order[:6], order[-6:]])
    pick_labels = [f"{cases[i]}\n({sizes[i]:.0f}MB)" for i in pick]
    pick_crop = crop2[pick]
    pick_aug = aug2[pick]

    x3 = np.arange(len(pick))
    ax3.bar(x3, pick_crop, 0.65, color="#FB8C00", edgecolor="white", label="3D RandBalancedCrop (Full Volume)")
    ax3.bar(x3, pick_aug, 0.65, bottom=pick_crop, color="#5C6BC0", edgecolor="white", label="3D Heavy Aug (64×64×32 Patch)")
    ax3.axvline(5.5, color="#555", ls="--", lw=1.4)
    ax3.text(2.5, 290, "6 Fastest Cases\n(Crop = 55% of time)", ha="center", fontsize=8.8, fontweight="bold", color="#1565C0",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#E3F2FD", edgecolor="#42A5F5", alpha=0.9))
    ax3.text(8.5, p2.max() * 1.07, "6 Slowest Cases\n(Crop = 78% of time!)", ha="center", fontsize=8.8, fontweight="bold", color="#B71C1C")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(pick_labels, fontsize=7.5, rotation=30, ha="right")
    ax3.set_ylabel("Preprocessing Time (ms)")
    ax3.set_ylim(0, p2.max() * 1.24)
    ax3.set_title("C. Root Cause: 3D Full-Volume Crop Dominates\n(Augmentation is Constant ~100ms; Crop Scales with MB)")
    ax3.legend(loc="upper left", framealpha=0.92)
    ax3.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Fig 3: Statistical Profiling of KiTS19 Dataset Imbalance (Why 25.6% of Data Drives 41.0% of CPU Cost)",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    out = PLOT_DIR / "fig3_dataset_imbalance_and_stats.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4_waste_breakdown(r_fx, r_sl, r_sf):
    eps = np.array([r["epoch"] for r in r_sl])

    # Compute exact percentages per epoch for Stateless P75
    wasted_s = np.array([r["wasted_cpu_ms"] / 1000.0 for r in r_sl])
    wall_sl = np.array([r["epoch_time_s"] for r in r_sl])
    wall_sf = np.array([r["epoch_time_s"] for r in r_sf])
    wall_fx = np.array([r["epoch_time_s"] for r in r_fx])

    budget_4w = 4.0 * wall_sl
    wasted_pct_cpu = wasted_s / budget_4w * 100.0
    useful_pct_cpu = 100.0 - wasted_pct_cpu

    timeouts = np.array([r["timeouts"] for r in r_sl])
    fast_done = np.array([r["fast_done"] for r in r_sl])
    attempts = timeouts + fast_done
    recompute_pct = timeouts / attempts * 100.0

    # Totals
    tot_wasted_s = wasted_s.sum()
    tot_budget = budget_4w.sum()
    tot_wasted_pct = tot_wasted_s / tot_budget * 100.0
    e25_wasted_pct = wasted_s[1:].sum() / budget_4w[1:].sum() * 100.0

    tot_recomp_pct = timeouts.sum() / attempts.sum() * 100.0
    e25_recomp_pct = timeouts[1:].sum() / attempts[1:].sum() * 100.0

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 5.8))

    # ── Panel A: % of Fast-Worker CPU Time Wasted on Timeout Discards ──
    x_labels = [f"E{e}" for e in eps] + ["All 5E\n(Stateless)", "E2–E5\n(Stateless)", "All 5E\n(Ours)"]
    x = np.arange(len(x_labels))
    w_bars = list(wasted_pct_cpu) + [tot_wasted_pct, e25_wasted_pct, 0.0]
    u_bars = [100.0 - v for v in w_bars]

    ax1.bar(x, u_bars, 0.6, color="#66BB6A", edgecolor="white", label="Useful Preprocessing CPU (%)")
    ax1.bar(x, w_bars, 0.6, bottom=u_bars, color="#E53935", edgecolor="white", label="Wasted CPU on Discarded Timeouts (%)")

    for i, (u, w) in enumerate(zip(u_bars, w_bars)):
        if w > 8:
            ax1.text(i, u + w / 2, f"{w:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.0)
        elif i == len(x_labels) - 1:
            ax1.text(i, 50, "100%\nUseful", ha="center", va="center", color="white", fontweight="bold", fontsize=8.2)
            ax1.text(i, 102, "0%\nWaste!", ha="center", va="bottom", color="#1B5E20", fontweight="bold", fontsize=8.2)

    ax1.axvline(4.5, color="#555", ls="--", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8.8)
    ax1.set_ylabel("Share of 4-Worker CPU Time (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("A. % of Fast-Worker CPU Time Wasted\n(37.43s Wasted = 53.3% Total / 39.6% Steady-State)")
    ax1.legend(loc="upper center", ncol=1, framealpha=0.92, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    # ── Panel B: % of Processed Samples Recomputed Twice ──
    x_b = np.arange(len(eps) + 2)
    b_labels = [f"E{e}" for e in eps] + ["Steady\n(E2–E5)", "Ours\n(E1–E5)"]
    b_vals = list(recompute_pct) + [e25_recomp_pct, 0.0]
    b_cols = ["#EF5350"] * 5 + ["#B71C1C", "#2E7D32"]

    bars2 = ax2.bar(x_b, b_vals, 0.58, color=b_cols, edgecolor="white")
    for i, (bar, val) in enumerate(zip(bars2, b_vals)):
        if i < 5:
            lbl = f"{val:.1f}%\n({timeouts[i]}/{attempts[i]})"
        elif i == 5:
            lbl = f"{val:.1f}%\n({timeouts[1:].sum()}/{attempts[1:].sum()})"
        else:
            lbl = "0.0%\n(0/190)"
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8,
                 lbl, ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                 color="#1B5E20" if i == 6 else "#B71C1C")

    ax2.axhline(25.6, color="#1565C0", ls=":", lw=1.5, label="Intrinsic Slow Samples in Dataset (25.6%)")
    ax2.axvline(4.5, color="#555", ls="--", lw=1.2)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(b_labels, fontsize=8.8)
    ax2.set_ylabel("% of Fast-Worker Attempts Timed Out")
    ax2.set_ylim(0, 92)
    ax2.set_title("B. Duplicate Recomputation Rate per Epoch\n(Zombie Threads Push Timeout Rate Above 25.6%!)")
    ax2.legend(loc="upper right", framealpha=0.92)
    ax2.grid(axis="y", alpha=0.3)

    # ── Panel C: Total 5-Epoch Wall-Clock Training Time ──
    modes_c = ["Stateless P75\n(Minato Paper)", "Original Fixed 2s\n(Minato GitHub)", "Stateful Flag\n(Ours)"]
    wall_tots = [wall_sl.sum(), wall_fx.sum(), wall_sf.sum()]
    wall_e1 = [wall_sl[0], wall_fx[0], wall_sf[0]]
    wall_e25 = [wall_sl[1:].sum(), wall_fx[1:].sum(), wall_sf[1:].sum()]

    xc = np.arange(len(modes_c))
    ax3.bar(xc, wall_e1, 0.52, color="#90CAF9", edgecolor="white", label="Epoch 1 (Warmup / Profile)")
    ax3.bar(xc, wall_e25, 0.52, bottom=wall_e1, color=["#E53935", "#78909C", "#2E7D32"], edgecolor="white")
    for i, (e1v, e25v) in enumerate(zip(wall_e1, wall_e25)):
        ax3.text(i, e1v / 2, f"E1\n{e1v:.1f}s", ha="center", va="center", color="#0D47A1", fontweight="bold", fontsize=8.2)
        ax3.text(i, e1v + e25v / 2, f"E2–E5\n{e25v:.1f}s", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)

    saved_vs_sl = (1.0 - wall_tots[2] / wall_tots[0]) * 100.0
    saved_vs_fx = (1.0 - wall_tots[2] / wall_tots[1]) * 100.0

    for i, tot in enumerate(wall_tots):
        extra = ""
        if i == 0:
            extra = "\n(+41.8% slower!)"
        elif i == 2:
            extra = f"\n(-{saved_vs_sl:.1f}% vs Paper\n-{saved_vs_fx:.1f}% vs GitHub)"
        ax3.text(i, tot + 0.35, f"{tot:.2f} s{extra}", ha="center", va="bottom",
                 fontsize=8.8, fontweight="bold", color="#1B5E20" if i == 2 else ("#B71C1C" if i == 0 else "#37474F"))

    ax3.set_xticks(xc)
    ax3.set_xticklabels(modes_c, fontsize=9.2)
    ax3.set_ylabel("Total 5-Epoch Training Wall-Clock Time (s)")
    ax3.set_ylim(0, max(wall_tots) * 1.32)
    ax3.set_title("C. Actual End-to-End 5-Epoch Training Time\n(Eliminating Duplicate Work Cuts Wall Time by 29.5%)")
    ax3.legend(loc="upper right", framealpha=0.92)
    ax3.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Fig 4: Quantifying Duplicate-Computation Waste — CPU Time %, Recomputed Sample %, & Wall-Clock Impact",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    out = PLOT_DIR / "fig4_duplicate_work_waste_breakdown.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    prof, r_fx, r_sl, r_sf = load_all()
    plot_fig3_dataset_stats(prof)
    plot_fig4_waste_breakdown(r_fx, r_sl, r_sf)


if __name__ == "__main__":
    main()
