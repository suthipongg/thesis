"""
SmartDataLoader: 1-Core First-Principles Auto-Configuration Middleware
Drop-in replacement for `torch.utils.data.DataLoader` on commodity hardware.
"""

from __future__ import annotations

import gc
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import psutil
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# 1. Core Data Shapes & Hardware Discovery
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CPUTopology:
    is_hybrid: bool
    p_core_groups: List[List[int]]   # Physical fast cores (P-cores on hybrid, all physical cores on server)
    e_core_groups: List[List[int]]   # Physical efficiency cores (empty on homogeneous server)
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
    def num_logical_cpus(self) -> int:
        return len(self.all_logical_cpus)


@dataclass(frozen=True)
class PipelineMemory:
    worker_uss_mb: float   # Sum of Private_Clean + Private_Dirty across worker processes (scales with W)
    ipc_shmem_mb: float    # Sum of Pss_Shmem across main + workers (baseline + scales with W * P)
    swap_mb: float

    @property
    def pipeline_mb(self) -> float:
        return self.worker_uss_mb + self.ipc_shmem_mb


@dataclass(frozen=True)
class TuningDecision:
    epoch: int
    num_workers: int
    prefetch_factor: int
    reason: str
    ram_budget_mb: float = 0.0


def detect_cpu_topology() -> CPUTopology:
    """Detects physical P-Cores vs E-Cores via Linux sysfs (`cpufreq` + `topology/core_id`)."""
    sys_cpu = Path("/sys/devices/system/cpu")
    core_map: Dict[int, List[int]] = {}
    core_freq: Dict[int, int] = {}
    logical: List[int] = []

    if sys_cpu.exists():
        for entry in sorted(sys_cpu.iterdir()):
            name = entry.name
            if not (name.startswith("cpu") and name[3:].isdigit()):
                continue
            topo_f = entry / "topology" / "core_id"
            freq_f = entry / "cpufreq" / "cpuinfo_max_freq"
            if not topo_f.exists():
                continue
            try:
                cid = int(topo_f.read_text().strip())
                khz = int(freq_f.read_text().strip()) if freq_f.exists() else 0
            except Exception:
                continue
            cpu_id = int(name[3:])
            logical.append(cpu_id)
            core_map.setdefault(cid, []).append(cpu_id)
            core_freq[cid] = max(core_freq.get(cid, 0), khz)

    if not core_map:
        n_log = os.cpu_count() or 4
        n_phys = psutil.cpu_count(logical=False) or n_log
        return CPUTopology(False, [[i] for i in range(n_phys)], [], list(range(n_log)), 0.0, 0.0)

    freqs = [f for f in core_freq.values() if f > 0]
    max_f, min_f = (max(freqs), min(freqs)) if freqs else (0, 0)
    is_hybrid = (max_f > 0) and (min_f < max_f)

    p_groups, e_groups, p_freqs, e_freqs = [], [], [], []
    # Split hybrid cores cleanly at the midpoint between observed min and max core frequencies
    split_f = 0.5 * (max_f + min_f) if is_hybrid else 0.0
    for cid in sorted(core_map):
        cpus = sorted(core_map[cid])
        f = core_freq.get(cid, 0)
        if not is_hybrid or f >= split_f:
            p_groups.append(cpus)
            p_freqs.append(f)
        else:
            e_groups.append(cpus)
            e_freqs.append(f)

    return CPUTopology(
        is_hybrid=is_hybrid,
        p_core_groups=p_groups,
        e_core_groups=e_groups,
        all_logical_cpus=sorted(logical),
        p_max_mhz=(max(p_freqs) / 1000.0) if p_freqs else 0.0,
        e_max_mhz=(max(e_freqs) / 1000.0) if e_freqs else 0.0,
    )


# ---------------------------------------------------------------------------
# 2. CoW-Free Linux smaps_rollup Measurement (USS vs Pss_Shmem)
# ---------------------------------------------------------------------------

def read_process_smaps_mb(pid: int) -> Dict[str, float]:
    """Reads true private memory (`USS`) and `Pss_Shmem` in MB without fork CoW double-counting."""
    out = {"uss_mb": 0.0, "shmem_mb": 0.0, "swap_mb": 0.0}
    try:
        priv_kb = 0.0
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if ":" not in line:
                continue
            k, rest = line.split(":", 1)
            kb = float(rest.strip().split()[0])
            if k in ("Private_Clean", "Private_Dirty"):
                priv_kb += kb
            elif k == "Pss_Shmem":
                out["shmem_mb"] = kb / 1024.0
            elif k == "SwapPss":
                out["swap_mb"] = kb / 1024.0
        out["uss_mb"] = priv_kb / 1024.0
    except Exception:
        pass
    return out


def measure_pipeline_memory(main_pid: Optional[int] = None) -> PipelineMemory:
    """Separately measures worker private RAM (`USS`) and IPC queue RAM (`Pss_Shmem`)."""
    pid = main_pid or os.getpid()
    main_mem = read_process_smaps_mb(pid)
    w_uss = w_shm = w_swap = 0.0
    try:
        for ch in psutil.Process(pid).children(recursive=True):
            if ch.is_running():
                cm = read_process_smaps_mb(ch.pid)
                w_uss += cm["uss_mb"]
                w_shm += cm["shmem_mb"]
                w_swap += cm["swap_mb"]
    except Exception:
        pass
    return PipelineMemory(
        worker_uss_mb=w_uss,
        ipc_shmem_mb=w_shm + main_mem["shmem_mb"],
        swap_mb=w_swap + main_mem["swap_mb"],
    )


def measure_pipeline_memory_mb(main_pid: Optional[int] = None) -> Dict[str, float]:
    """Dict wrapper preserving benchmark harness compatibility."""
    m = measure_pipeline_memory(main_pid)
    return {
        "worker_uss_mb": m.worker_uss_mb,
        "ipc_shmem_mb": m.ipc_shmem_mb,
        "pipeline_mb": m.pipeline_mb,
        "swap_mb": m.swap_mb,
    }


def _batch_tensor_mb(batch: Any) -> float:
    if isinstance(batch, torch.Tensor):
        return (batch.numel() * batch.element_size()) / (1024.0 ** 2)
    if isinstance(batch, np.ndarray):
        return batch.nbytes / (1024.0 ** 2)
    if isinstance(batch, (list, tuple)):
        return sum(_batch_tensor_mb(x) for x in batch)
    if isinstance(batch, dict):
        return sum(_batch_tensor_mb(v) for v in batch.values())
    return 0.0


# ---------------------------------------------------------------------------
# 3. Warmup Timing Proxy & Worker Core-Affinity Initializer
# ---------------------------------------------------------------------------

class _ProfiledDatasetProxy(Dataset):
    """Used only during Epoch-1 warmup to measure single-worker `__getitem__` latency."""

    def __init__(self, dataset: Dataset, buf: Any, idx: Any, active: Any, max_rec: int):
        self.dataset, self.buf, self.idx, self.active, self.max_rec = dataset, buf, idx, active, max_rec

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int):
        if self.active.value == 1:
            t0 = time.perf_counter()
            item = self.dataset[i]
            dt = time.perf_counter() - t0
            with self.idx.get_lock():
                pos = self.idx.value
                if pos < self.max_rec:
                    self.buf[pos] = dt
                    self.idx.value = pos + 1
            return item
        return self.dataset[i]


class _WorkerAffinityInitializer:
    """Pins 1 worker process per physical fast core and optionally caps intra-worker threads to 1."""

    def __init__(
        self,
        core_assignments: List[List[int]],
        user_init_fn: Optional[Callable] = None,
        cap_omp: bool = True,
    ):
        self.core_assignments = core_assignments
        self.user_init_fn = user_init_fn
        self.cap_omp = cap_omp

    def __call__(self, worker_id: int):
        if self.core_assignments:
            try:
                os.sched_setaffinity(0, set(self.core_assignments[worker_id % len(self.core_assignments)]))
            except Exception:
                pass
        if self.cap_omp:
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
        if self.user_init_fn is not None:
            self.user_init_fn(worker_id)


# ---------------------------------------------------------------------------
# 4. SmartDataLoader: 1-Core First-Principles Middleware
# ---------------------------------------------------------------------------

class SmartDataLoader:
    """
    First-Principles Drop-in Replacement for PyTorch DataLoader.

    Single Core Logic:
      1. Warmup at (W0=1, P0=1) for `warmup_batches` to measure:
         - producer/consumer timing (t_fetch, t_gpu)
         - Linux smaps_rollup breakdown: m_uss (per-worker private RAM) & M_shm0 (fixed IPC baseline)
         - exact tensor batch size m_batch
      2. Closed-form RAM model (P queued + 1 in-flight batch per worker):
           M_hat(W, P) = M_shm0 + W * m_uss + W * (P + 1) * m_batch <= (1 - ram_margin) * budget
      3. Closed-form selection over fast physical cores W in {1..C_fast}, P in {1, 2}:
         - Let W_req = ceil(t_fetch / t_gpu).
         - If GPU can be saturated within budget (W >= W_req): pick smallest W, then largest P.
         - Else (data/RAM-bound): pick largest W, then largest P (auto-lowers P: 2->1 to preserve W).
      4. At each epoch boundary, re-evaluate the same solver only if live RAM exceeds budget.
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
        ram_margin: float = 0.10,
        warmup_batches: int = 10,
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
        self.ram_safety_ratio = ram_safety_ratio
        self.ram_margin = ram_margin
        self.warmup_batches = warmup_batches
        self.pin_p_cores = pin_p_cores
        self.verbose = verbose

        self.topology = detect_cpu_topology()
        self._explicit_budget = ram_budget_mb is not None
        avail_mb = psutil.virtual_memory().available / (1024.0 ** 2)
        self.ram_budget_mb = float(ram_budget_mb) if self._explicit_budget else max(256.0, avail_mb * ram_safety_ratio)

        # Warmup profiler state (RawValue avoids SemLock overhead after warmup)
        max_rec = max(64, warmup_batches * batch_size * 2)
        self._timing_buf = mp.Array("d", max_rec)
        self._timing_idx = mp.Value("i", 0)
        self._prof_active = mp.RawValue("i", 1)
        self._proxy_ds = _ProfiledDatasetProxy(dataset, self._timing_buf, self._timing_idx, self._prof_active, max_rec)

        # Minimal safe warmup seed: (W0=1, P0=1) cuts warmup RAM in half vs W0=2
        self.current_workers = 1
        self.current_prefetch = 1
        self.epoch_idx = 0
        self.profiled = False
        self.decisions: List[TuningDecision] = []
        self._loader: Optional[DataLoader] = None
        self._active_tag: Optional[Tuple[int, int, bool]] = None

        # First-principles measured parameters (populated after Epoch-1 warmup)
        self.t_fetch_ms: float = 0.0
        self.t_gpu_ms: float = 0.0
        self.m_uss_mb: float = 0.0
        self.m_batch_mb: float = 0.0
        self.m_shm_base_mb: float = 0.0

        if self.verbose:
            hyb = (
                f"Hybrid ({self.topology.num_p_cores}P@{self.topology.p_max_mhz:.0f}MHz + "
                f"{self.topology.num_e_cores}E@{self.topology.e_max_mhz:.0f}MHz)"
                if self.topology.is_hybrid
                else f"Homogeneous ({self.topology.num_p_cores} Physical Cores)"
            )
            print(f"[SmartDataLoader] Topology={hyb} | RAM Budget={self.ram_budget_mb:.0f} MB | Seed=(W=1, P=1)")

    def __len__(self) -> int:
        return (len(self.raw_dataset) // self.batch_size) if self.drop_last else math.ceil(len(self.raw_dataset) / self.batch_size)

    def _shutdown_loader(self):
        if self._loader is not None:
            it = getattr(self._loader, "_iterator", None)
            if it is not None and hasattr(it, "_shutdown_workers"):
                try:
                    it._shutdown_workers()
                except Exception:
                    pass
            self._loader = None
            gc.collect()

    def _create_loader(self, num_workers: int, prefetch_factor: int) -> DataLoader:
        self._shutdown_loader()
        kwargs: Dict[str, Any] = dict(
            dataset=self.raw_dataset if self.profiled else self._proxy_ds,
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
            kwargs["persistent_workers"] = bool(self.profiled)
            # Pin exclusively to fast physical cores (P-cores on hybrid, physical cores on server)
            groups = [self.topology.p_core_groups[i % self.topology.num_p_cores] for i in range(num_workers)] if self.pin_p_cores else []
            kwargs["worker_init_fn"] = _WorkerAffinityInitializer(groups, self.user_worker_init_fn, cap_omp=True)
        return DataLoader(**kwargs)

    def predict_ram_mb(self, w: int, p: int) -> float:
        """First-principles queue model: M_shm0 + W*m_uss + W*(P + 1)*m_batch (P queued + 1 in-flight per worker)."""
        if w == 0:
            return self.m_shm_base_mb + self.m_batch_mb
        return self.m_shm_base_mb + w * self.m_uss_mb + w * (p + 1) * self.m_batch_mb

    def _solve_optimal_config(self, budget_mb: float) -> Tuple[int, int, float, str]:
        """Single closed-form First-Principles solver over fast physical cores and P in {1, 2}."""
        c_fast = max(1, self.topology.num_p_cores)
        safe_cap = budget_mb * (1.0 - self.ram_margin)
        omega = self.t_fetch_ms / max(self.t_gpu_ms, 0.25)
        w_req = max(1, math.ceil(omega))

        feasible = [
            (w, p, self.predict_ram_mb(w, p))
            for w in range(1, c_fast + 1)
            for p in (1, 2)
            if self.predict_ram_mb(w, p) <= safe_cap
        ]
        if not feasible:
            return 0, 1, self.predict_ram_mb(0, 1), f"RAM scarce (safe_cap={safe_cap:.0f}MB) -> W*=0"

        # Compute-bound / GPU-saturated: minimize W to save RAM, tie-break higher P
        sat = [x for x in feasible if x[0] >= w_req]
        if sat:
            min_w = min(x[0] for x in sat)
            best = max([x for x in sat if x[0] == min_w], key=lambda x: x[1])
            return best[0], best[1], best[2], f"GPU-saturated (omega={omega:.2f}, W_req={w_req} -> W*={best[0]}, P*={best[1]})"

        # Data-bound / RAM-constrained: maximize W (fast cores), tie-break higher P
        best = max(feasible, key=lambda x: (x[0], x[1]))
        return best[0], best[1], best[2], f"Fast-core/RAM-bounded (omega={omega:.2f} -> W*={best[0]}, P*={best[1]})"

    def __iter__(self) -> Iterable[Any]:
        self.epoch_idx += 1
        tag = (self.current_workers, self.current_prefetch, self.profiled)
        if self._loader is None or self._active_tag != tag:
            self._loader = self._create_loader(self.current_workers, self.current_prefetch)
            self._active_tag = tag

        use_cuda = torch.cuda.is_available()
        do_warmup = (not self.profiled) and (self.current_workers > 0)
        self._prof_active.value = 1 if do_warmup else 0

        n_batches = max(1, len(self))
        mid_b, last_b = max(1, n_batches // 2), max(1, n_batches - 1)
        t_yield: Optional[float] = None
        b_cnt = 0
        gpu_ms: List[float] = []
        batch_mbs: List[float] = []
        peak_mem = PipelineMemory(0.0, 0.0, 0.0)

        raw_iter = iter(self._loader)
        while True:
            if do_warmup and t_yield is not None and b_cnt <= self.warmup_batches:
                if use_cuda:
                    torch.cuda.synchronize()
                if b_cnt >= 3:
                    gpu_ms.append((time.perf_counter() - t_yield) * 1000.0)
            try:
                batch = next(raw_iter)
            except StopIteration:
                break

            b_cnt += 1
            if do_warmup:
                if b_cnt <= 4:
                    batch_mbs.append(_batch_tensor_mb(batch))
                # Sample every warmup batch + mid/last to capture true active-worker USS peak
                if b_cnt <= self.warmup_batches or b_cnt in (mid_b, last_b):
                    m = measure_pipeline_memory()
                    peak_mem = PipelineMemory(
                        worker_uss_mb=max(peak_mem.worker_uss_mb, m.worker_uss_mb),
                        ipc_shmem_mb=max(peak_mem.ipc_shmem_mb, m.ipc_shmem_mb),
                        swap_mb=max(peak_mem.swap_mb, m.swap_mb),
                    )
                if b_cnt == self.warmup_batches:
                    self._prof_active.value = 0
            elif b_cnt in (mid_b, last_b):
                m = measure_pipeline_memory()
                if m.pipeline_mb > peak_mem.pipeline_mb:
                    peak_mem = m

            t_yield = time.perf_counter()
            yield batch

        if use_cuda:
            torch.cuda.synchronize()

        if do_warmup:
            self._finish_warmup(gpu_ms, batch_mbs, peak_mem)
        else:
            self._recheck_ram_budget(peak_mem)

    def _finish_warmup(self, gpu_ms: List[float], batch_mbs: List[float], peak_mem: PipelineMemory):
        self.profiled = True
        n_rec = self._timing_idx.value
        self.t_fetch_ms = (float(np.median(self._timing_buf[:n_rec])) * 1000.0 * self.batch_size) if n_rec > 0 else 10.0
        self.t_gpu_ms = float(np.median(gpu_ms)) if gpu_ms else 10.0

        # Direct physical decomposition from Linux smaps_rollup at (W0=1, P0=1)
        self.m_batch_mb = float(np.mean(batch_mbs)) if batch_mbs else 1.0
        self.m_uss_mb = peak_mem.worker_uss_mb / max(1, self.current_workers)
        slots_0 = self.current_workers * (self.current_prefetch + 1)
        self.m_shm_base_mb = max(0.0, peak_mem.ipc_shmem_mb - slots_0 * self.m_batch_mb)

        budget = self._live_budget_mb(peak_mem.pipeline_mb)
        w_new, p_new, pred_mb, reason = self._solve_optimal_config(budget)
        self.decisions.append(TuningDecision(self.epoch_idx, w_new, p_new, reason, budget))
        if self.verbose:
            print(
                f"[SmartDataLoader] Warmup (W0=1,P0=1): t_fetch={self.t_fetch_ms:.1f}ms, t_gpu={self.t_gpu_ms:.1f}ms | "
                f"m_uss={self.m_uss_mb:.1f}MB, m_batch={self.m_batch_mb:.1f}MB, shm0={self.m_shm_base_mb:.1f}MB -> "
                f"(W*={w_new}, P*={p_new}) [Pred {pred_mb:.0f}/{budget:.0f} MB] | {reason}"
            )
        self.current_workers, self.current_prefetch = w_new, p_new

    def _live_budget_mb(self, current_pipeline_mb: float) -> float:
        if self._explicit_budget:
            return self.ram_budget_mb
        avail_mb = psutil.virtual_memory().available / (1024.0 ** 2)
        return max(256.0, (avail_mb + current_pipeline_mb) * self.ram_safety_ratio)

    def _recheck_ram_budget(self, peak_mem: PipelineMemory):
        """Re-invokes the same 1-Core solver at epoch boundary only if RAM exceeds active budget."""
        budget = self._live_budget_mb(peak_mem.pipeline_mb)
        if peak_mem.pipeline_mb <= budget or self.current_workers == 0:
            return
        # Update observed per-worker USS monotonically from latest live measurement
        self.m_uss_mb = max(self.m_uss_mb, peak_mem.worker_uss_mb / self.current_workers)
        old = (self.current_workers, self.current_prefetch)
        w_new, p_new, pred_mb, _ = self._solve_optimal_config(budget)
        if (w_new, p_new) >= old:
            w_new, p_new = (self.current_workers, self.current_prefetch - 1) if self.current_prefetch > 1 else (max(0, self.current_workers - 1), 1)
        self.current_workers, self.current_prefetch = w_new, p_new
        reason = f"Budget Re-solve ({peak_mem.pipeline_mb:.0f}MB > {budget:.0f}MB) -> {old} -> {(w_new, p_new)} [Pred {pred_mb:.0f}MB]"
        self.decisions.append(TuningDecision(self.epoch_idx, w_new, p_new, reason, budget))
        if self.verbose:
            print(f"[SmartDataLoader] {reason}")
