---
description: Always-on engineering, verification, and domain rules for the Master's thesis workspace.
---

# Thesis Workspace Rules

## Interaction & Decision Discipline
- When the user asks an opinion question ("ดีมั้ย", "ควรทำมั้ย", "คุยกันก่อน"), act as a strict advisor / Devil's Advocate and do **not** edit files until the user explicitly confirms.
- Never delete historical research notes or experiment logs; preserve reviewable history.

## Engineering & Anti-Slop (Poteto Core)
- Prefer **1 minimal First-Principles core logic** over multi-component bloat. Subtract dead code and speculative guards before adding features.
- No unjustified magic numbers in formulas or solvers; derive parameters from measured OS/hardware values (e.g., Linux `smaps_rollup` `USS` vs `Pss_Shmem`, hardware core frequencies).
- Define data shapes and invariants before writing code; keep diffs minimal and readable.
- For non-trivial coding, refactoring, or benchmarking, activate the global `poteto-mode` skill.

## Verification & Benchmark Integrity
- Never claim a fix or speedup without running it on real hardware and inspecting actual output.
- Report run count, spread (`mean ± std`), and honest boundary conditions; ensure fair baseline parity (isolate confounders such as `OMP_NUM_THREADS=1` vs affinity pinning).
- Check `nvidia-smi` before GPU runs and never kill unknown external GPU processes.

## Domain Accuracy & Obsidian Conventions
- Always say **Worker Processes** (never "Worker Threads") for PyTorch `DataLoader`.
- `tf.data` AUTOTUNE uses **Gradient Descent on an M/M/1/k Queueing Model** (not Hill-Climbing).
- Never cite `Synergy` (OSDI '22) as a DataLoader.
- Include Obsidian YAML frontmatter and `[[wiki-links]]` in new thesis Markdown notes.
