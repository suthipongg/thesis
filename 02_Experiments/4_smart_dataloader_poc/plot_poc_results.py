"""
Experiment 4: Publication-Quality Plots for SmartDataLoader PoC
===============================================================
Generates 2 advisor-ready multi-panel figures:
  1. fig1_poc_3scenarios_dashboard.png : 2x3 dashboard (Throughput + GPU Busy% on top;
     Peak Pipeline RAM vs Budget Ceiling + OOM markers on bottom) across 3 distinct regimes.
  2. fig2_topology_and_safety_ablations.png : (A) Hybrid P-Core vs E-Core & Mixed Ring
     ablation on Intel i5-12450HX, (B) Dynamic RAM-Spike Emergency Guard 6-epoch timeline.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
RES_DIR = SCRIPT_DIR / "results"
PLOT_DIR = RES_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "legend.fontsize": 9,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

SYS_META = {
    "B0_Default_W0": ("Default\n(W=0)", "#90A4AE"),
    "B1_Naive_CPUCount": ("Naive\n(CPU=12)", "#E53935"),
    "B2_DLCache_RateMatch": ("DLCache\n(ω Rate)", "#FB8C00"),
    "B3_tfdata_Reactive": ("tf.data\n(Reactive)", "#8E24AA"),
    "B4_Plumber_Static": ("Plumber\n(Static LP)", "#1E88E5"),
    "Ours_SmartDataLoader": ("SmartDL\n(Ours)", "#2E7D32"),
}


def plot_fig1_dashboard():
    with open(RES_DIR / "poc_benchmark_results.json") as f:
        all_res = json.load(f)

    sc_keys = [
        ("S1_Vision2D_DataBound", "S1: 2D Vision Data-Bound\n(Imagenette2-320 · MobileNetV3 + Heavy Aug)"),
        ("S2_Vision2D_ComputeBound", "S2: 2D Vision Compute-Bound\n(Imagenette2-320 · ResNet-50 AMP + Light Aug)"),
        ("S3_Medical3D_KiTS19_TightRAM", None),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(19, 10.2))

    for col, (sc_id, short_title) in enumerate(sc_keys):
        sc = all_res[sc_id]
        budget = sc["ram_budget_mb"]
        if short_title is None:
            short_title = f"S3: 3D Medical High-Memory\n(KiTS19 3D-UNet, Tight {budget:.0f}MB Budget)"
        items = sc["results"]

        labels = [SYS_META[r["system"]][0] for r in items]
        colors = [SYS_META[r["system"]][1] for r in items]
        ooms = [r["oom"] for r in items]
        oom_runs = [r.get("oom_runs", 1 if r["oom"] else 0) for r in items]
        reps = [r.get("repeats", 1) for r in items]
        tputs = [0.0 if r["oom"] else r["steady_throughput"] for r in items]
        tput_stds = [0.0 if r["oom"] else r.get("steady_throughput_std", 0.0) for r in items]
        rams = [
            max([run["peak_ram_mb"] for run in r.get("runs", [])] + [r["peak_ram_mb"]])
            if r.get("oom_runs", 0) > 0
            else r["peak_ram_mb"]
            for r in items
        ]
        ram_stds = [
            0.0 if r.get("oom_runs", 0) > 0 else r.get("peak_ram_std", 0.0)
            for r in items
        ]
        cfgs = [r["final_config"] for r in items]
        gpus = [r["steady_gpu_busy_pct"] for r in items]

        x = np.arange(len(items))

        # ── Top Row: Steady-State Throughput (mean ± std) ──
        ax_t = axes[0, col]
        max_tp = max([t + s for t, s in zip(tputs, tput_stds) if t > 0] + [1.0])
        bars_t = ax_t.bar(
            x, tputs, yerr=tput_stds, capsize=3.5,
            error_kw=dict(ecolor="#263238", lw=1.2, alpha=0.85),
            color=colors, edgecolor="white", width=0.62,
        )

        for i, (tp, ts, is_oom, orun, rep, cfg, gpu) in enumerate(
            zip(tputs, tput_stds, ooms, oom_runs, reps, cfgs, gpus)
        ):
            if is_oom:
                ax_t.text(
                    i, max_tp * 0.08, f"✖ OOM\n({orun}/{rep} runs)\n({cfg})",
                    ha="center", va="bottom", color="#B71C1C", fontweight="bold", fontsize=8.2,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFEBEE", edgecolor="#E53935"),
                )
            else:
                unit_fmt = f"{tp:.1f}±{ts:.1f}" if tp >= 20 else f"{tp:.2f}±{ts:.2f}"
                warn = f"\n(! OOM {orun}/{rep})" if orun > 0 else f"\nGPU {gpu:.0f}%"
                ax_t.text(
                    i, tp + ts + max_tp * 0.025,
                    f"{unit_fmt}\n({cfg}){warn}",
                    ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold",
                    color="#E65100" if orun > 0 else ("#1B5E20" if items[i]["system"] == "Ours_SmartDataLoader" else "#263238"),
                )

        ax_t.set_xticks(x)
        ax_t.set_xticklabels(labels, fontsize=8.8)
        unit_lbl = "Volumes / sec" if "3D" in sc_id else "Images / sec"
        ax_t.set_ylabel(f"Steady-State Throughput ({unit_lbl})")
        ax_t.set_title(short_title)
        ax_t.set_ylim(0, max_tp * 1.38)
        ax_t.grid(axis="y", alpha=0.3)

        # ── Bottom Row: Peak Pipeline RAM vs Budget (mean ± std) ──
        ax_m = axes[1, col]
        bar_cols_m = ["#B71C1C" if is_oom else ("#EF6C00" if orun > 0 else c) for c, is_oom, orun in zip(colors, ooms, oom_runs)]
        ax_m.bar(
            x, rams, yerr=ram_stds, capsize=3.5,
            error_kw=dict(ecolor="#263238", lw=1.1, alpha=0.8),
            color=bar_cols_m, edgecolor="white", width=0.62, alpha=0.9,
        )
        ax_m.axhline(budget, color="#D32F2F", ls="--", lw=1.8, label=f"Safe RAM Budget ({budget:.0f} MB)")

        max_m = max([rm + rs for rm, rs in zip(rams, ram_stds)] + [budget])
        for i, (rm, rs, is_oom, orun, rep) in enumerate(zip(rams, ram_stds, ooms, oom_runs, reps)):
            if is_oom:
                tag = f"{rm:.0f} MB\n(OOM {orun}/{rep})"
                tcol = "#B71C1C"
            elif orun > 0:
                tag = f"{rm:.0f} MB\n(OOM {orun}/{rep})"
                tcol = "#E65100"
            else:
                tag = f"{rm:.0f}±{rs:.0f} MB" if rs >= 1.0 else f"{rm:.0f} MB"
                tcol = "#1B5E20" if items[i]["system"] == "Ours_SmartDataLoader" else "#37474F"
            ax_m.text(
                i, rm + rs + max_m * 0.025, tag,
                ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                color=tcol,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78),
            )

        ax_m.set_xticks(x)
        ax_m.set_xticklabels(labels, fontsize=8.8)
        ax_m.set_ylabel("Peak Pipeline RAM — USS + IPC (MB)")
        ax_m.set_title(f"Memory Footprint vs Budget ({sc_id.split('_')[0]})")
        ax_m.set_ylim(0, max_m * 1.28)
        ax_m.legend(loc="upper left", framealpha=0.92)
        ax_m.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Fig 1: SmartDataLoader PoC — 5 Baselines vs Ours Across 3 Distinct Workload Regimes (3 Interleaved Repeats, mean ± std)\n"
        "(Intel i5-12450HX 4P+4E · 16GB Commodity Laptop · RTX 3050 6GB · True Linux smaps_rollup Memory)",
        fontsize=13.2, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = PLOT_DIR / "fig1_poc_3scenarios_dashboard.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig2_ablations():
    with open(RES_DIR / "ablation_hybrid_topology.json") as f:
        topo_res = json.load(f)
    with open(RES_DIR / "ablation_rollback_guard.json") as f:
        guard_res = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8))

    # ── Panel A: Hybrid CPU Topology & Straggler Ring Ablation ──
    labels_a = [r["label"] for r in topo_res]
    tputs_a = [r["throughput"] for r in topo_res]
    waits_a = [r["wait_ms"] for r in topo_res]
    rams_a = [r["peak_ram_mb"] for r in topo_res]
    cols_a = ["#2E7D32", "#00897B", "#1E88E5", "#FB8C00", "#8E24AA", "#E53935"]

    xa = np.arange(len(topo_res))
    bars = ax1.bar(xa, tputs_a, color=cols_a[:len(topo_res)], edgecolor="white", width=0.58)
    max_ta = max(tputs_a)
    for i, (tp, wt, rm) in enumerate(zip(tputs_a, waits_a, rams_a)):
        ax1.text(
            i, tp + max_ta * 0.025,
            f"{tp:.1f}\nWait {wt:.1f}ms\n{rm:.0f}MB",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold",
            color="#1B5E20" if i == 0 else "#263238",
        )

    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a, fontsize=8.0)
    ax1.set_ylabel("Steady-State Throughput (img/s)")
    ax1.set_title("A. Hybrid CPU Topology & Round-Robin Straggler Effect\n(4 P-Cores @ 4.4GHz vs 4 E-Cores @ 3.1GHz on i5-12450HX)")
    ax1.set_ylim(0, max_ta * 1.32)
    ax1.grid(axis="y", alpha=0.3)

    # ── Panel B: Dynamic RAM-Spike Emergency Guard Timeline ──
    tl = guard_res["timeline"]
    eps = [r["epoch"] for r in tl]
    rams = [r["peak_ram_mb"] for r in tl]
    buds = [r["budget_mb"] for r in tl]
    cfgs = [r["config"] for r in tl]
    tps = [r["throughput"] for r in tl]

    ax2.plot(eps, buds, "r--", lw=2.2, marker="s", ms=6, label="Active Safe RAM Budget (MB)")
    ax2.plot(eps, rams, "o-", color="#2E7D32", lw=2.6, ms=8, label="SmartDataLoader Peak Pipeline RAM (MB)")
    ax2.fill_between(eps, 0, rams, color="#66BB6A", alpha=0.15)

    max_y = max(buds + rams)
    for e, rm, bd, cfg, tp in zip(eps, rams, buds, cfgs, tps):
        put_below = (rm <= bd) and ((bd - rm) < 130)
        y_off = -34 if put_below else 13
        ax2.annotate(
            f"({cfg})\n{rm:.0f}MB | {tp:.1f}v/s",
            (e, rm), textcoords="offset points", xytext=(0, y_off),
            ha="center", fontsize=8.0, fontweight="bold",
            color="#B71C1C" if rm > bd else "#1B5E20",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF8E1" if rm > bd else "#E8F5E9",
                      edgecolor="#F57C00" if rm > bd else "#4CAF50", alpha=0.94),
        )

    ax2.axvline(3.5, color="#D32F2F", ls=":", lw=1.6)
    ax2.text(3.58, max_y * 1.12, f"External Memory Spike!\n(Budget drops {buds[0]:.0f} → {buds[-1]:.0f} MB)",
             fontsize=8.6, fontweight="bold", color="#B71C1C")

    ax2.set_xlabel("Training Epoch (3D KiTS19 UNet)")
    ax2.set_ylabel("Pipeline Physical Memory (MB)")
    ax2.set_title("B. Dynamic Memory-Spike Adaptation & Epoch-Boundary Guard\n(Warmup → Jump to Optimal → Proactive Step-Down Under RAM Pressure)")
    ax2.set_xticks(eps)
    ax2.set_xlim(0.48, len(eps) + 0.52)
    ax2.set_ylim(0, max_y * 1.28)
    ax2.legend(loc="lower left", framealpha=0.92)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        "Fig 2: Hardware-Level Ablations — P-Core Affinity Pinning & Dynamic Memory Safety Guard",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out = PLOT_DIR / "fig2_topology_and_safety_ablations.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_fig1_dashboard()
    plot_fig2_ablations()
