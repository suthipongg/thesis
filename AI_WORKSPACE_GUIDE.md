# AI Workspace Guide & Context (System Instructions)

> **⚠️ FOR AI ASSISTANT:**
> When starting a new session in this workspace, ALWAYS read this file FIRST to understand the thesis context, directory structure, and specific formatting rules.
> If you create a new directory or change the workflow, you MUST update this file.

## 1. Project Context

- **Domain:** Systems for Machine Learning / High-Performance Computing (HPC)
- **Topic:** Proactive Memory- and Topology-Aware Auto-Configuration Middleware for PyTorch DataLoader on Commodity Hardware
- **Core Problem:** PyTorch DataLoader requires manual tuning of `num_workers` and `prefetch_factor`. Too few → GPU Starvation. Too many → Out-of-Memory (OOM) crash or Hybrid CPU E-Core Straggler degradation.
- **Target Solution:** A Python Drop-in Middleware (`SmartDataLoader`) that auto-detects Hybrid P/E-Core topology, performs a single-pass Warmup Micro-Profile (`smaps_rollup` USS + IPC memory & fetch/GPU service times), jointly solves for `(num_workers, prefetch_factor)` under a strict RAM budget with P-Core Affinity, and guards execution via Epoch-Boundary Safety Rollback.
- **Primary Baselines (Path A):** (1) PyTorch Default `W=0`, (2) Naive `os.cpu_count()`, (3) DLCache-style Rate-Matching ($\omega = t_{\text{fetch}}/t_{\text{gpu}}$), (4) `tf.data`-style Reactive Feedback Auto-Tuning, and (5) Plumber-style Static Homogeneous Resource Model. *(Note: MinatoLoader [EuroSys '26] addresses per-sample skew routing rather than parameter auto-configuration and is discussed in Chapter 2 / Exploratory Detour only, NOT as a primary experimental baseline.)*
- **Research Positioning:** Local In-Node, Commodity HW (16–32GB RAM, Hybrid P/E-Core CPUs, Single CUDA GPU), zero dataset conversion, zero C++ recompilation.

## 2. Directory Structure & Rules

This workspace is designed to be fully compatible with **Obsidian (Zettelkasten method)**. All markdown files must use `[[Links]]` and YAML frontmatter (`tags`, `aliases`).

```
thesis/
├── 00_Master_Dashboard.md       ← MOC / Entry point (Obsidian)
├── 01_Research_Idea.md          ← Core thesis blueprint (Gap Analysis, Q&A, Final Direction)
├── 02_Research_Diary.md         ← Daily logbook + Advisor meeting notes
├── AI_WORKSPACE_GUIDE.md        ← This file
│
├── 01_Knowledge_Base/
│   ├── 00_Knowledge_Base_Index.md   ← Index / Table of contents for KB
│   ├── 01_Papers/                   ← Raw PDF papers (source of truth)
│   ├── 02_Notes/                    ← Markdown summaries, analyses, plans
│   │   ├── Data_Pipeline_Bottlenecks_and_PyTorch_Limitations.md
│   │   ├── MinatoLoader_Citation_and_Foundation_Analysis.md
│   │   ├── AutoTuning_Taxonomy_and_Advisor_Feedback.md
│   │   ├── MVT_Thesis_Decision_and_Roadmap.md ← Final Path A vs B MVT decision & 8-week plan
│   │   ├── Advisor_Reset_Storyline.md  ← Complete Research Journey & PoC reset script for Advisor
│   │   ├── Core_Baselines_and_2026_Deep_Dive.md ← Detailed study guide on SmartDataLoader + 6 Core Papers + 2026 citations
│   │   ├── Thesis_Roadmap.md        ← 4-Phase execution plan
│   │   └── Presentation_Script.md  ← Advisor proposal presentation script
│   └── 03_Papers_MD/               ← AI-readable Markdown copies of papers
│
├── 02_Experiments/
│   ├── requirements.txt
│   ├── 1_train_discover/           ← Experiment 1: initial training discovery
│   ├── 2_experiment_scaling/       ← Experiment 2: worker/throughput scaling
│   │   └── experiment_summary.md   ← Analysis: OS Page Cache, GPU Starvation findings
│   ├── 3_minatoloader_baseline/    ← Experiment 3: Exploratory detour on MinatoLoader (EuroSys '26)
│   │   ├── 3.1_light_baseline/     ← Light augmentation baseline
│   │   ├── 3.2_heavy_comparison/   ← Heavy augmentation B1 (4W) vs B2 (8W)
│   │   ├── 3.3_adaptive_scheduler/ ← C1 (Dynamic Worker Scheduler) & C2 (Adaptive P75) -> proved mid-epoch Python spawn overhead
│   │   ├── 3.4_worker_scaling_sweep/ ← Dual-Perspective (Mode A vs B) -> discovered Hybrid P/E-Core cliff & IPC Lock Contention
│   │   ├── 3.5_stateful_flag_routing/ ← Profile-Once Stateful Flag-Based Fast/Slow Routing
│   │   └── 3.6_dynamic_validation/ ← Progressive & Loss-Aware Dynamic Validation Scheduling
│   └── 4_smart_dataloader_poc/     ← Experiment 4 (CORE THESIS PoC): SmartDataLoader vs 5 Auto-Tuning Baselines
│       ├── smart_dataloader.py     ← Drop-in Topology- & Memory-Aware Middleware
│       ├── run_poc_benchmark.py    ← Isolated 3-Scenario × 6-System Benchmark + Ablations
│       ├── plot_poc_results.py     ← Publication dashboard generator
│       └── experiment_summary.md   ← Complete empirical & mathematical summary
│
└── 03_Thesis_Draft/               ← Draft chapters of the master's thesis
```

### Key Rules per Directory

- **`01_Knowledge_Base/01_Papers/`:** Raw PDF files only. Do NOT write notes here.
- **`01_Knowledge_Base/02_Notes/`:** All analytical outputs — paper summaries, research plans, meeting notes, presentations. Always add YAML frontmatter and `[[wiki-links]]`.
- **`02_Experiments/`:** Source code and Jupyter notebooks. Keep `experiment_summary.md` alongside the code. Reference from `02_Research_Diary.md`.
- **`03_Thesis_Draft/`:** Draft thesis chapters only.
- **Root files:** Only `00_Master_Dashboard.md`, `01_Research_Idea.md`, `02_Research_Diary.md`, and this guide.

## 3. Behavioral Guidelines for AI

1. **Language:** Respond in Thai using professional, academic, yet concise language unless instructed otherwise.
2. **Coding:** Focus on optimization, profiling, and hardware-level performance issues (I/O, Memory, Concurrency).
3. **Obsidian Integration:** Whenever generating a markdown file, include properties (tags/aliases) and use `[[wiki-links]]` to connect it to `00_Master_Dashboard` or other relevant files.
4. **Maintenance:** If you add a new major component or change the structural logic of this repository, update this `AI_WORKSPACE_GUIDE.md` immediately.
5. **Citations & References:** ALWAYS include direct links (e.g., `[Link Text](file:///...)` for local files or `[Link Text](https://...)` for web URLs) and exact quotes when summarizing papers, extracting statistics, or quoting claims. This ensures the user can easily verify and read the original sources without searching.
6. **Terminology:** Always use "Worker Processes" (NOT "Worker Threads") when referring to PyTorch DataLoader workers spawned via `torch.multiprocessing`. tf.data uses "Threads" internally (C++), but PyTorch uses Processes.
7. **Key Corrections to Remember:**
   - tf.data auto-tuning uses **Gradient Descent on M/M/1/k Queueing Model** (NOT Hill-Climbing).
   - **Synergy** (OSDI '22) is a Cluster Scheduler, NOT a DataLoader or CNN quantization tool. Do NOT cite it in the context of data loading.
   - MinatoLoader is tested on **512GB RAM HPC**, NOT commodity hardware. Its Section 5.5 shows it *tolerates* memory constraints but does NOT *proactively tune* based on available RAM.

## 4. Lean Engineering & No-Slop Rules (Poteto-Inspired)

1. **Minimum Viable Code:** Write the simplest code that proves the research hypothesis. Do NOT add speculative abstractions, unused dataclasses, or defensive layers not backed by an actual experiment or figure.
2. **One Feature = One Evidence:** Every mechanism in `smart_dataloader.py` must map directly to a measured table row or ablation plot. If it is not evaluated, cut it.
3. **Explicit Data Shapes First:** State tensor shapes, RAM budgets, and metric units up front before coding benchmarks.
4. **No-Slop Prose & Zero Note Deletion:** Keep explanations concise and direct (cut filler text), avoid duplicating documents across files, and **never delete existing research notes** so the user can always review the full trail.
5. **Verify Before Claiming:** Never assume code or plots work — run them on real hardware and inspect generated figures before reporting done.
