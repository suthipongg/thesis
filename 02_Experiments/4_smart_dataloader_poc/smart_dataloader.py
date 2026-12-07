"""
SmartDataLoader: Proactive Memory- and Topology-Aware Auto-Configuration Middleware
===================================================================================
Drop-in Python middleware wrapping `torch.utils.data.DataLoader` for Commodity Hardware.

Core Innovations:
1. Hybrid CPU Topology Discovery & P-Core Affinity Pinning:
   Reads Linux sysfs (`/sys/devices/system/cpu/`) to separate physical Performance
   Cores (P-Cores) from Efficiency Cores (E-Cores), pins workers to P-Cores via
   `os.sched_setaffinity`, and enforces `torch.set_num_threads(1)` to prevent
   OpenMP/MKL thread oversubscription.
2. Zero-Hook Warmup Micro-Profiler + Linux `smaps_rollup` Memory Modeling:
   Profiles per-sample CPU fetch time (`t_fetch`), GPU compute step time (`t_gpu`),
   true incremental worker physical memory (`USS` + `Pss_Shmem` from `/proc/<pid>/smaps_rollup`),
   and batch tensor footprint (`m_batch`) during the first `warmup_batches` of Epoch 1.
3. Proactive Joint `(num_workers, prefetch_factor)` Constrained Rate-Matching Solver:
   Jointly selects `(W*, P*)` to match producer/consumer rates while strictly obeying
   the host RAM budget (`W * (m_uss + P * m_batch) <= M_budget`) and prioritizing P-Cores.
4. Epoch-Boundary Reconfiguration & Two-Tier Safety Rollback:
   Applies `(W*, P*)` cleanly between epochs (avoiding mid-epoch Python respawn overhead),
   monitors live memory pressure, and rolls back automatically if throughput regresses.
"""

from __future__ import annotations

import os
import gc
import time
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import psutil
import numpy as np
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# 1. Linux Hybrid CPU Topology Inspector
# ---------------------------------------------------------------------------

@dataclass
class CPUTopology:
    is_hybrid: bool
    p_core_groups: List[List[int]]      # Each entry = logical CPUs belonging to 1 physical P-core
    e_core_groups: List[List[int]]      # Each entry = logical CPUs belonging to 1 physical E-core
    all_logical_cpus: List[int]
    p_max_mhz: float
    e_max_mhz: float

    @property
    def num_p_cores(self) -> int:
        return len(self.p_core_groups)

    @property
    def num_e_cores(self) -> int:
        return len(self.e_core_groups)

    @property
    def num_physical_cores(self) -> int:
        return self.num_p_cores + self.num_e_cores

    @property
    def num_logical_cpus(self) -> int:
        return len(self.all_logical_cpus)

    @property
    def p_primary_cpus(self) -> List[int]:
        return [grp[0] for grp in self.p_core_groups]

    @property
    def e_primary_cpus(self) -> List[int]:
        return [grp[0] for grp in self.e_core_groups]


def detect_cpu_topology() -> CPUTopology:
    """Auto-detects physical P-Cores vs E-Cores from Linux sysfs."""
    sys_cpu = Path("/sys/devices/system/cpu")
    core_map: Dict[int, List[int]] = {}
    core_freq: Dict[int, int] = {}
    logical_list: List[int] = []

    if sys_cpu.exists():
        for entry in sorted(sys_cpu.iterdir()):
            name = entry.name
            if not (name.startswith("cpu") and name[3:].isdigit()):
                continue
            cpu_id = int(name[3:])
            topo_file = entry / "topology" / "core_id"
            freq_file = entry / "cpufreq" / "cpuinfo_max_freq"
            if not topo_file.exists():
                continue
            try:
                core_id = int(topo_file.read_text().strip())
                max_khz = int(freq_file.read_text().strip()) if freq_file.exists() else 0
            except Exception:
                continue
            logical_list.append(cpu_id)
            core_map.setdefault(core_id, []).append(cpu_id)
            core_freq[core_id] = max(core_freq.get(core_id, 0), max_khz)

    if not core_map:
        n_log = os.cpu_count() or 4
        n_phys = psutil.cpu_count(logical=False) or n_log
        groups = [[i] for i in range(n_phys)]
        return CPUTopology(
            is_hybrid=False,
            p_core_groups=groups,
            e_core_groups=[],
            all_logical_cpus=list(range(n_log)),
            p_max_mhz=0.0,
            e_max_mhz=0.0,
        )

    for cid in core_map:
        core_map[cid] = sorted(core_map[cid])

    freqs = [f for f in core_freq.values() if f > 0]
    max_f = max(freqs) if freqs else 0
    min_f = min(freqs) if freqs else 0

    is_hybrid = (max_f > 0) and (min_f < 0.85 * max_f)
    p_groups: List[List[int]] = []
    e_groups: List[List[int]] = []
    p_freqs: List[int] = []
    e_freqs: List[int] = []

    for cid in sorted(core_map.keys()):
        f = core_freq.get(cid, 0)
        if not is_hybrid or f >= 0.85 * max_f:
            p_groups.append(core_map[cid])
            p_freqs.append(f)
        else:
            e_groups.append(core_map[cid])
            e_freqs.append(f)

    return CPUTopology(
        is_hybrid=is_hybrid,
        p_core_groups=p_groups,
        e_core_groups=e_groups,
        all_logical_cpus=sorted(logical_list),
        p_max_mhz=(max(p_freqs) / 1000.0) if p_freqs else 0.0,
        e_max_mhz=(max(e_freqs) / 1000.0) if e_freqs else 0.0,
    )


# ---------------------------------------------------------------------------
# 2. Linux `/proc/<pid>/smaps_rollup` Physical Memory Inspector
# ---------------------------------------------------------------------------

def read_process_smaps_mb(pid: int) -> Dict[str, float]:
    """
    Reads true incremental physical memory (USS = Private_Clean + Private_Dirty,
    PSS, Pss_Shmem, SwapPss) from `/proc/<pid>/smaps_rollup` in MB.
    Avoids double-counting shared fork() Copy-on-Write library pages!
    """
    smaps_path = Path(f"/proc/{pid}/smaps_rollup")
    out = {"uss_mb": 0.0, "pss_mb": 0.0, "shmem_mb": 0.0, "rss_mb": 0.0, "swap_mb": 0.0}
    try:
        text = smaps_path.read_text()
        priv_clean = 0.0
        priv_dirty = 0.0
        for line in text.splitlines():
            if ":" not in line:
                continue
            k, rest = line.split(":", 1)
            val_kb = float(rest.strip().split()[0])
            if k == "Private_Clean":
                priv_clean = val_kb
            elif k == "Private_Dirty":
                priv_dirty = val_kb
            elif k == "Pss":
                out["pss_mb"] = val_kb / 1024.0
            elif k == "Pss_Shmem":
                out["shmem_mb"] = val_kb / 1024.0
            elif k == "Rss":
                out["rss_mb"] = val_kb / 1024.0
            elif k == "SwapPss":
                out["swap_mb"] = val_kb / 1024.0
        out["uss_mb"] = (priv_clean + priv_dirty) / 1024.0
    except Exception:
        try:
            rss = psutil.Process(pid).memory_info().rss / (1024.0 ** 2)
            out["rss_mb"] = rss
            out["uss_mb"] = rss * 0.35
            out["pss_mb"] = rss * 0.50
        except Exception:
            pass
    return out


def measure_pipeline_memory_mb(main_pid: Optional[int] = None) -> Dict[str, float]:
    """
    Measures total incremental physical RAM consumed by DataLoader worker processes
    and IPC shared memory (`sum(worker USS + worker Pss_Shmem) + main Pss_Shmem`).
    """
    pid = main_pid or os.getpid()
    main_mem = read_process_smaps_mb(pid)
    worker_uss = 0.0
    worker_pss = 0.0
    worker_shmem = 0.0
    worker_swap = 0.0
    n_children = 0

    try:
        parent = psutil.Process(pid)
        for ch in parent.children(recursive=True):
            if ch.is_running():
                cm = read_process_smaps_mb(ch.pid)
                worker_uss += cm["uss_mb"]
                worker_pss += cm["pss_mb"]
                worker_shmem += cm["shmem_mb"]
                worker_swap += cm["swap_mb"]
                n_children += 1
    except Exception:
        pass

    pipeline_mb = worker_uss + worker_shmem + main_mem["shmem_mb"]
    return {
        "pipeline_mb": pipeline_mb,
        "worker_uss_mb": worker_uss,
        "worker_pss_mb": worker_pss,
        "ipc_shmem_mb": worker_shmem + main_mem["shmem_mb"],
        "swap_mb": worker_swap + main_mem["swap_mb"],
        "num_workers_alive": n_children,
    }


def estimate_batch_tensor_mb(batch: Any) -> float:
    """Recursively computes total tensor memory footprint of a yielded batch in MB."""
    if isinstance(batch, torch.Tensor):
        return (batch.numel() * batch.element_size()) / (1024.0 ** 2)
    elif isinstance(batch, np.ndarray):
        return batch.nbytes / (1024.0 ** 2)
    elif isinstance(batch, (list, tuple)):
        return sum(estimate_batch_tensor_mb(x) for x in batch)
    elif isinstance(batch, dict):
        return sum(estimate_batch_tensor_mb(v) for v in batch.values())
    return 0.0


# ---------------------------------------------------------------------------
# 3. Lightweight Dataset Timing Proxy & Worker Affinity Initializer
# ---------------------------------------------------------------------------

class _ProfiledDatasetProxy(Dataset):
    """Transparently measures per-sample `__getitem__` latency during warmup only."""

    def __init__(self, dataset: Dataset, timing_buf: Any, timing_idx: Any, active_flag: Any, max_records: int):
        self.dataset = dataset
        self.timing_buf = timing_buf
        self.timing_idx = timing_idx
        self.active_flag = active_flag
        self.max_records = max_records

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        if self.active_flag.value == 1:
            t0 = time.perf_counter()
            item = self.dataset[idx]
            dt = time.perf_counter() - t0
            with self.timing_idx.get_lock():
                pos = self.timing_idx.value
                if pos < self.max_records:
                    self.timing_buf[pos] = dt
                    self.timing_idx.value = pos + 1
            return item
        return self.dataset[idx]


class _WorkerAffinityInitializer:
    """Top-level picklable `worker_init_fn` that pins workers to target CPU cores and sets threads=1."""

    def __init__(self, core_assignments: List[List[int]], user_init_fn: Optional[Callable] = None):
        self.core_assignments = core_assignments
        self.user_init_fn = user_init_fn

    def __call__(self, worker_id: int):
        # 1. Pin worker process to dedicated physical CPU core group (P-Core first!)
        # Keeping both SMT siblings of 1 physical P-Core in the mask while bounding
        # intra-worker OpenMP/ATen threads to 1 maximizes L2 cache locality and leaves
        # the sibling Hyper-Thread free for main-thread CUDA dispatch!
        if self.core_assignments:
            cpus = self.core_assignments[worker_id % len(self.core_assignments)]
            try:
                os.sched_setaffinity(0, set(cpus))
            except Exception:
                pass

        # 2. Prevent OpenMP / MKL / ATen intra-op thread oversubscription (1 thread/worker)
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        try:
            torch.set_num_threads(1)
        except Exception:
            pass

        if self.user_init_fn is not None:
            self.user_init_fn(worker_id)


# ---------------------------------------------------------------------------
# 4. SmartDataLoader Drop-in Middleware
# ---------------------------------------------------------------------------

@dataclass
class TuningDecision:
    epoch: int
    num_workers: int
    prefetch_factor: int
    reason: str
    t_fetch_ms: float = 0.0
    t_gpu_ms: float = 0.0
    m_worker_uss_mb: float = 0.0
    m_batch_mb: float = 0.0
    predicted_ram_mb: float = 0.0
    ram_budget_mb: float = 0.0


class SmartDataLoader:
    """
    Proactive Memory- and Topology-Aware Drop-in Replacement for PyTorch DataLoader.

    Usage:
        loader = SmartDataLoader(dataset, batch_size=32, shuffle=True, pin_memory=True)
        for epoch in range(epochs):
            for batch in loader:
                ...
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        shuffle: bool = False,
        pin_memory: bool = True,
        drop_last: bool = False,
        collate_fn: Optional[Callable] = None,
        worker_init_fn: Optional[Callable] = None,
        ram_budget_mb: Optional[float] = None,
        ram_safety_ratio: float = 0.70,
        warmup_batches: int = 20,
        rollback_threshold: float = 0.05,
        pin_p_cores: bool = True,
        verbose: bool = True,
    ):
        self.raw_dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.user_worker_init_fn = worker_init_fn
        self.warmup_batches = warmup_batches
        self.rollback_threshold = rollback_threshold
        self.pin_p_cores = pin_p_cores
        self.verbose = verbose

        # 1. Detect Hybrid CPU Topology
        self.topology = detect_cpu_topology()

        # 2. Determine Safe Pipeline RAM Budget (MB)
        avail_mb = psutil.virtual_memory().available / (1024.0 ** 2)
        if ram_budget_mb is not None:
            self.ram_budget_mb = float(ram_budget_mb)
        else:
            self.ram_budget_mb = max(256.0, avail_mb * ram_safety_ratio)

        # 3. Shared buffer for Warmup Micro-Profiler (RawValue avoids SemLock contention)
        self._max_prof_samples = max(64, warmup_batches * batch_size * 2)
        self._timing_buf = mp.Array("d", self._max_prof_samples)
        self._timing_idx = mp.Value("i", 0)
        self._prof_active = mp.RawValue("i", 1)
        self.dataset = _ProfiledDatasetProxy(
            self.raw_dataset, self._timing_buf, self._timing_idx, self._prof_active, self._max_prof_samples
        )

        # 4. Choose safe initial Warmup Seed (W0, P0)
        # Start conservatively with W0=min(2, num_p_cores), P0=1 so even large-tensor
        # workloads never OOM during the 20-batch micro-profiling window!
        self.current_workers = min(2, max(1, self.topology.num_p_cores))
        self.current_prefetch = 1

        # Tracking state across epochs
        self.epoch_idx = 0
        self.profiled = False
        self.history: List[Dict[str, Any]] = []
        self.decisions: List[TuningDecision] = []
        self.best_config: Tuple[int, int] = (self.current_workers, self.current_prefetch)
        self.best_throughput: float = 0.0
        self.locked_after_rollback: bool = False
        self._loader: Optional[DataLoader] = None

        # Cached profile parameters
        self.m_worker_base_mb: float = 35.0
        self.m_batch_eff_mb: float = 4.0
        self.t_fetch_ms: float = 10.0
        self.t_gpu_ms: float = 10.0

        if self.verbose:
            hyb_str = (
                f"Hybrid ({self.topology.num_p_cores}P@{self.topology.p_max_mhz:.0f}MHz + "
                f"{self.topology.num_e_cores}E@{self.topology.e_max_mhz:.0f}MHz)"
                if self.topology.is_hybrid
                else f"Homogeneous ({self.topology.num_physical_cores} Cores)"
            )
            print(
                f"[SmartDataLoader] Topology={hyb_str} | RAM Budget={self.ram_budget_mb:.0f} MB | "
                f"Warmup Seed=(W={self.current_workers}, P={self.current_prefetch})"
            )

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.raw_dataset) // self.batch_size
        return math.ceil(len(self.raw_dataset) / self.batch_size)

    def _build_core_assignments(self, num_workers: int) -> List[List[int]]:
        """Assigns workers to dedicated physical P-Cores first, then E-Cores only if exceeded."""
        if not self.pin_p_cores or num_workers <= 0:
            return []
        ordered_groups = list(self.topology.p_core_groups) + list(self.topology.e_core_groups)
        if not ordered_groups:
            return []
        return [ordered_groups[i % len(ordered_groups)] for i in range(num_workers)]

    def _shutdown_loader(self):
        if self._loader is not None:
            it = getattr(self._loader, "_iterator", None)
            if it is not None and hasattr(it, "_shutdown_workers"):
                try:
                    it._shutdown_workers()
                except Exception:
                    pass
            try:
                self._loader._iterator = None
            except Exception:
                pass
            self._loader = None
            gc.collect()

    def _create_loader(self, num_workers: int, prefetch_factor: int) -> DataLoader:
        self._shutdown_loader()
        # Bypass _ProfiledDatasetProxy completely after Epoch 1 warmup for zero steady-state overhead!
        active_dataset = self.raw_dataset if self.profiled else self.dataset
        kwargs: Dict[str, Any] = dict(
            dataset=active_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=num_workers,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
        )
        if self.collate_fn is not None:
            kwargs["collate_fn"] = self.collate_fn

        if num_workers > 0:
            kwargs["prefetch_factor"] = max(1, prefetch_factor)
            # Only persist workers AFTER Epoch 1 warmup so warmup seed tears down cleanly
            kwargs["persistent_workers"] = bool(self.profiled)
            core_groups = self._build_core_assignments(num_workers)
            kwargs["worker_init_fn"] = _WorkerAffinityInitializer(core_groups, self.user_worker_init_fn)

        return DataLoader(**kwargs)

    def _solve_optimal_config(
        self,
        t_fetch_ms: float,
        t_gpu_ms: float,
        m_worker_base_mb: float,
        m_batch_eff_mb: float,
    ) -> Tuple[int, int, float, str]:
        """
        Joint Constrained Rate-Matching Solver over (W, P):
          1. Rate-matching target: omega = 1.15 * (t_fetch / t_gpu)
          2. Proactive RAM constraint: W * (m_worker_base + P * m_batch_eff) <= M_budget
          3. Hybrid CPU topology model: P-Cores give speed 1.0x; E-Cores give 0.55x minus contention penalty.
        """
        c_p = max(1, self.topology.num_p_cores)
        c_e = self.topology.num_e_cores
        max_w = c_p + c_e
        # Frequency + IPC ratio of E-Core relative to P-Core
        freq_ratio = (
            (self.topology.e_max_mhz / self.topology.p_max_mhz)
            if (self.topology.is_hybrid and self.topology.p_max_mhz > 0 and self.topology.e_max_mhz > 0)
            else 1.0
        )
        eta_e = (freq_ratio * 0.80) if self.topology.is_hybrid else 0.90

        omega = 1.15 * (t_fetch_ms / max(t_gpu_ms, 0.25))

        def eff_speed(w: int) -> float:
            """
            Round-Robin Ring Throughput Model for PyTorch DataLoader on Hybrid CPUs:
              - For 1 <= W <= C_P: homogeneous P-Core ring -> rate = W
              - For W > C_P: strict round-robin batch ordering (_rcvd_idx) paces the
                ring by the slowest worker (E-Core service time = t_P / eta_E), minus
                IPC/cache contention overhead -> rate = eta_E * W - 0.05 * (W - C_P)^1.5
            """
            if w <= 0:
                return 0.45
            if not self.topology.is_hybrid or w <= c_p:
                return float(w) - 0.02 * max(0, w - 1)
            e_used = w - c_p
            return max(0.5, eta_e * float(w) - 0.05 * (e_used ** 1.5))

        def pred_ram(w: int, p: int) -> float:
            if w == 0:
                return m_batch_eff_mb
            # Physical pipeline RAM = W * (worker private heap + (P + 0.65) * IPC/pin batch buffers)
            # with a 1.10x allocator safety margin
            return 1.10 * w * (m_worker_base_mb + (p + 0.65) * m_batch_eff_mb)

        # Enumerate RAM-feasible (W, P) candidates (P in {1, 2} avoids excessive /dev/shm page bloat)
        feasible: List[Tuple[int, int, float]] = []
        for w in range(1, max_w + 1):
            for p in (1, 2):
                m_est = pred_ram(w, p)
                if m_est <= self.ram_budget_mb:
                    feasible.append((w, p, m_est))

        if not feasible:
            # Extreme RAM scarcity: fallback to W=0 in-process to guarantee zero OOM crash!
            return 0, 1, m_batch_eff_mb, "Extreme RAM scarcity -> Safe fallback W=0 (0 OOM)"

        # Case A: Check if GPU can be saturated within P-Core Safe Zone (1 <= W <= C_P)
        p_zone_saturating = [
            (w, p, m_est) for (w, p, m_est) in feasible
            if w <= c_p and eff_speed(w) >= omega
        ]
        if p_zone_saturating:
            # Pick MINIMUM W that saturates GPU (saves RAM & CPU!), then moderate P (2 if fits, else 1)
            min_w = min(x[0] for x in p_zone_saturating)
            p_cands = [x for x in p_zone_saturating if x[0] == min_w]
            target_p = 2 if omega <= 1.8 else 3
            best = min(p_cands, key=lambda x: abs(x[1] - target_p))
            return (
                best[0],
                best[1],
                best[2],
                f"Saturated GPU in P-Core Safe Zone (omega={omega:.2f} -> W*={best[0]}<={c_p}P, P*={best[1]})",
            )

        # Case B: Data-bound workload (omega > C_P) or RAM-constrained below omega
        # Maximize effective ingestion rate, requiring >15% predicted gain to justify spilling onto E-Cores
        best_p_zone = [x for x in feasible if x[0] <= c_p]
        best_all = feasible

        def utility(w: int, p: int) -> float:
            # Higher P slightly smooths burst variance (+3% per buffer step)
            return min(omega, eff_speed(w)) * (1.0 + 0.03 * math.log(p + 1))

        top_all = max(best_all, key=lambda x: (utility(x[0], x[1]), -x[0], -x[2]))
        if best_p_zone:
            top_p = max(best_p_zone, key=lambda x: (utility(x[0], x[1]), -x[0], -x[2]))
            # Only cross into E-Core zone if predicted utility beats P-Core cap by >18%
            if top_all[0] > c_p and utility(top_all[0], top_all[1]) <= 1.18 * utility(top_p[0], top_p[1]):
                return (
                    top_p[0],
                    top_p[1],
                    top_p[2],
                    f"Capped at P-Core Sweet Spot + RAM Budget (omega={omega:.2f} -> W*={top_p[0]}, P*={top_p[1]})",
                )

        return (
            top_all[0],
            top_all[1],
            top_all[2],
            f"Max RAM-Safe Rate (omega={omega:.2f} -> W*={top_all[0]}, P*={top_all[1]})",
        )

    def __iter__(self) -> Iterable[Any]:
        self.epoch_idx += 1

        # Rebuild loader if not yet created, configuration changed, or switching from warmup to persistent steady-state
        desired_tag = (self.current_workers, self.current_prefetch, self.profiled)
        if self._loader is None or getattr(self, "_active_cfg", None) != desired_tag:
            self._loader = self._create_loader(self.current_workers, self.current_prefetch)
            self._active_cfg = desired_tag

        use_cuda = torch.cuda.is_available()
        do_warmup_profile = (not self.profiled) and (self.current_workers > 0)
        self._prof_active.value = 1 if do_warmup_profile else 0

        total_batches_est = max(1, len(self))
        mid_batch = max(1, total_batches_est // 2)
        last_alive_batch = max(1, total_batches_est - 1)

        epoch_t0 = time.perf_counter()
        batch_count = 0
        total_samples = 0
        wait_times_ms: List[float] = []
        gpu_step_times_ms: List[float] = []
        batch_sizes_mb: List[float] = []
        peak_pipeline_mb = 0.0
        peak_swap_mb = 0.0

        raw_iter = iter(self._loader)
        t_after_yield: Optional[float] = None

        while True:
            t_enter = time.perf_counter()
            if do_warmup_profile and t_after_yield is not None and batch_count <= self.warmup_batches:
                # Sync CUDA ONLY during the short Epoch-1 warmup window; zero overhead in steady-state!
                if use_cuda:
                    torch.cuda.synchronize()
                    t_enter = time.perf_counter()
                if batch_count >= 3:  # Skip first 2 batches (cuDNN benchmark / JIT warmup)
                    gpu_step_times_ms.append((t_enter - t_after_yield) * 1000.0)

            try:
                batch = next(raw_iter)
            except StopIteration:
                break

            t_got = time.perf_counter()
            wait_times_ms.append((t_got - t_enter) * 1000.0)
            batch_count += 1

            first_tensor = batch[0] if isinstance(batch, (tuple, list)) else batch
            b_n = int(first_tensor.shape[0]) if hasattr(first_tensor, "shape") else self.batch_size
            total_samples += b_n

            if do_warmup_profile:
                if batch_count <= 4:
                    batch_sizes_mb.append(estimate_batch_tensor_mb(batch))
                if batch_count in (2, self.warmup_batches, mid_batch, last_alive_batch):
                    mem = measure_pipeline_memory_mb()
                    peak_pipeline_mb = max(peak_pipeline_mb, mem["pipeline_mb"])
                    peak_swap_mb = max(peak_swap_mb, mem["swap_mb"])
                if batch_count == self.warmup_batches:
                    self._prof_active.value = 0  # Disable per-sample timer immediately
            else:
                # Steady-state: lightweight active-queue RAM checks at midpoint & pre-drain batch
                if batch_count == mid_batch or batch_count == last_alive_batch:
                    mem = measure_pipeline_memory_mb()
                    peak_pipeline_mb = max(peak_pipeline_mb, mem["pipeline_mb"])
                    peak_swap_mb = max(peak_swap_mb, mem["swap_mb"])

            t_after_yield = time.perf_counter()
            yield batch

        if use_cuda:
            torch.cuda.synchronize()
        epoch_sec = max(1e-6, time.perf_counter() - epoch_t0)
        tput = total_samples / epoch_sec
        avg_wait_ms = float(np.mean(wait_times_ms[1:])) if len(wait_times_ms) > 1 else 0.0

        epoch_stat = {
            "epoch": self.epoch_idx,
            "workers": self.current_workers,
            "prefetch": self.current_prefetch,
            "throughput": round(tput, 2),
            "epoch_sec": round(epoch_sec, 3),
            "avg_wait_ms": round(avg_wait_ms, 2),
            "peak_pipeline_mb": round(peak_pipeline_mb, 1),
            "peak_swap_mb": round(peak_swap_mb, 1),
        }
        self.history.append(epoch_stat)

        # ── Epoch-Boundary Control Logic ──
        if do_warmup_profile:
            self._finalize_warmup_and_reconfigure(gpu_step_times_ms, batch_sizes_mb, peak_pipeline_mb, tput)
        else:
            self._check_safety_guard_and_rollback(peak_pipeline_mb, tput)

    def _finalize_warmup_and_reconfigure(
        self,
        gpu_step_times_ms: List[float],
        batch_sizes_mb: List[float],
        peak_pipeline_mb: float,
        warmup_tput: float,
    ):
        self.profiled = True
        self.best_throughput = warmup_tput
        self.best_config = (self.current_workers, self.current_prefetch)

        n_rec = self._timing_idx.value
        if n_rec > 0:
            sample_secs = np.array(self._timing_buf[:n_rec])
            # Skip very first cold-import outliers using median
            self.t_fetch_ms = float(np.median(sample_secs)) * 1000.0 * self.batch_size
        else:
            self.t_fetch_ms = 10.0

        warmup_n = max(1, min(len(gpu_step_times_ms), self.warmup_batches))
        self.t_gpu_ms = float(np.median(gpu_step_times_ms[:warmup_n])) if gpu_step_times_ms else 10.0

        raw_batch_mb = float(np.mean(batch_sizes_mb)) if batch_sizes_mb else 2.0
        # Account for IPC shared-memory buffer + pin_memory staging overhead (~1.35x tensor bytes)
        self.m_batch_eff_mb = max(0.5, raw_batch_mb * 1.35)

        w0 = max(1, self.current_workers)
        p0 = max(1, self.current_prefetch)
        per_worker_total = peak_pipeline_mb / w0
        self.m_worker_base_mb = max(15.0, per_worker_total - (p0 + 0.65) * self.m_batch_eff_mb)

        w_new, p_new, pred_mb, reason = self._solve_optimal_config(
            self.t_fetch_ms, self.t_gpu_ms, self.m_worker_base_mb, self.m_batch_eff_mb
        )

        dec = TuningDecision(
            epoch=self.epoch_idx,
            num_workers=w_new,
            prefetch_factor=p_new,
            reason=reason,
            t_fetch_ms=round(self.t_fetch_ms, 2),
            t_gpu_ms=round(self.t_gpu_ms, 2),
            m_worker_uss_mb=round(self.m_worker_base_mb, 1),
            m_batch_mb=round(self.m_batch_eff_mb, 1),
            predicted_ram_mb=round(pred_mb, 1),
            ram_budget_mb=round(self.ram_budget_mb, 1),
        )
        self.decisions.append(dec)

        if self.verbose:
            print(
                f"[SmartDataLoader] Warmup Profile: t_fetch={self.t_fetch_ms:.1f}ms/batch, "
                f"t_gpu={self.t_gpu_ms:.1f}ms/batch | m_worker={self.m_worker_base_mb:.1f}MB, "
                f"m_batch={self.m_batch_eff_mb:.1f}MB -> Next Epoch Config: (W*={w_new}, P*={p_new}) "
                f"[Pred RAM={pred_mb:.0f}/{self.ram_budget_mb:.0f} MB] | {reason}"
            )

        self.current_workers = w_new
        self.current_prefetch = p_new

    def _check_safety_guard_and_rollback(self, peak_pipeline_mb: float, epoch_tput: float):
        # Tier 1: Proactive Memory Emergency Guard (exceeding active safe RAM budget)
        if peak_pipeline_mb > 0.99 * self.ram_budget_mb and self.current_workers > 0:
            old_cfg = (self.current_workers, self.current_prefetch)
            obs_per_worker = peak_pipeline_mb / max(1, self.current_workers)
            obs_base = max(
                15.0,
                (obs_per_worker / 1.02) - (self.current_prefetch + 0.65) * self.m_batch_eff_mb,
            )
            self.m_worker_base_mb = max(self.m_worker_base_mb, obs_base)
            w_sol, p_sol, _, _ = self._solve_optimal_config(
                self.t_fetch_ms, self.t_gpu_ms, self.m_worker_base_mb, self.m_batch_eff_mb
            )
            if (w_sol, p_sol) >= old_cfg:
                if self.current_prefetch > 1:
                    w_sol, p_sol = self.current_workers, self.current_prefetch - 1
                else:
                    w_sol, p_sol = max(0, self.current_workers - 1), 1
            self.current_workers, self.current_prefetch = w_sol, p_sol
            new_cfg = (self.current_workers, self.current_prefetch)
            # Reset rollback baseline to the new RAM-safe regime so Tier-2 never reverts into OOM
            self.best_config = new_cfg
            self.best_throughput = 0.0
            if new_cfg != old_cfg:
                reason = (
                    f"RAM Guard Triggered ({peak_pipeline_mb:.0f}MB > {self.ram_budget_mb:.0f}MB Budget) "
                    f"-> Re-solved {old_cfg} -> {new_cfg}"
                )
                self.decisions.append(
                    TuningDecision(
                        epoch=self.epoch_idx,
                        num_workers=self.current_workers,
                        prefetch_factor=self.current_prefetch,
                        reason=reason,
                        ram_budget_mb=self.ram_budget_mb,
                    )
                )
                if self.verbose:
                    print(f"[SmartDataLoader] {reason}")
                return

        # Tier 2: Throughput Non-Regression Safety Rollback
        if epoch_tput > self.best_throughput:
            self.best_throughput = epoch_tput
            self.best_config = (self.current_workers, self.current_prefetch)
        elif (
            not self.locked_after_rollback
            and (self.current_workers, self.current_prefetch) != self.best_config
            and epoch_tput < (1.0 - self.rollback_threshold) * self.best_throughput
        ):
            bad_cfg = (self.current_workers, self.current_prefetch)
            self.current_workers, self.current_prefetch = self.best_config
            self.locked_after_rollback = True
            reason = (
                f"Safety Rollback! Tput dropped {epoch_tput:.1f} < {self.best_throughput:.1f} "
                f"on {bad_cfg} -> Reverted to {self.best_config}"
            )
            self.decisions.append(
                TuningDecision(
                    epoch=self.epoch_idx,
                    num_workers=self.current_workers,
                    prefetch_factor=self.current_prefetch,
                    reason=reason,
                    ram_budget_mb=self.ram_budget_mb,
                )
            )
            if self.verbose:
                print(f"[SmartDataLoader] {reason}")
