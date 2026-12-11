"""
Experiment 4: Proof-of-Concept Benchmark for SmartDataLoader (MVT Path A)
=========================================================================
Each (scenario, system) run executes in a clean isolated Python subprocess so
zero worker RSS, `/dev/shm` buffers, or CUDA caches leak across baselines.

Baselines compared (MinatoLoader excluded per advisor alignment):
  B0: PyTorch Default (W=0)
  B1: Naive Max-CPU Heuristic (W=os.cpu_count()=12, P=2, unpinned)
  B2: DLCache-Style Rate-Matching (W=ceil(t_fetch/t_gpu), P=2, RAM & Hybrid blind)
  B3: tf.data-Style Reactive Feedback Tuner (steps W=1->2->4->6->8, RAM-blind)
  B4: Plumber-Style Static Resource Model (RAM-constrained LP ratio, homogeneous CPU, P=2 fixed)
  Ours: SmartDataLoader (Hybrid P-Core Pinning + Proactive Joint (W,P) smaps_rollup Budget + Rollback)
"""

from __future__ import annotations

import os
import sys
import csv
import gc
import json
import time
import math
import argparse
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from PIL import Image
import scipy.ndimage
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as tvm

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from smart_dataloader import (
    SmartDataLoader,
    detect_cpu_topology,
    measure_pipeline_memory_mb,
    _WorkerAffinityInitializer,
)

KITS_DIR = Path("/home/mew/Desktop/mew/study/Master degree/thesis/00_datasets/kits19_preproc")
IMAGENETTE_DIR = Path("/home/mew/Desktop/mew/study/Master degree/thesis/00_datasets/imagenette2-320/train")
RES_DIR = SCRIPT_DIR / "results"
TMP_DIR = RES_DIR / "isolated_runs"
RES_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Datasets & Models
# ---------------------------------------------------------------------------

def load_imagenette_samples(num_images: int = 960) -> List[Tuple[Path, int]]:
    """Loads a deterministic class-balanced subset of real ImageNet JPEGs from Imagenette2-320."""
    if not IMAGENETTE_DIR.exists():
        raise FileNotFoundError(f"Imagenette2-320 not found at {IMAGENETTE_DIR}")
    class_dirs = sorted(d for d in IMAGENETTE_DIR.iterdir() if d.is_dir())
    per_cls = [sorted(d.glob("*.JPEG")) for d in class_dirs]
    samples: List[Tuple[Path, int]] = []
    idx = 0
    while len(samples) < num_images:
        added = False
        for c, files in enumerate(per_cls):
            if idx < len(files) and len(samples) < num_images:
                samples.append((files[idx], c))
                added = True
        if not added:
            break
        idx += 1
    return samples


class RealJPEGDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], heavy_aug: bool = True):
        self.samples = [(str(p), int(c)) for p, c in samples]
        if heavy_aug:
            self.tf = T.Compose([
                T.RandomResizedCrop(224, scale=(0.5, 1.0)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
                T.GaussianBlur(kernel_size=5, sigma=(0.5, 2.0)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
            x = self.tf(img)
        return x, label


class KiTS19HighMemDataset(Dataset):
    """
    Real 3D CT Volumes from `00_datasets/kits19_preproc` with 3-Window Hounsfield Unit (HU)
    preprocessing (`[wide, soft_tissue, kidney_cortex]` at `128x128x96`, ~60 MB per batch of 2
    in `/dev/shm` IPC shared memory) + 3D Gaussian denoising.
    """

    def __init__(self, num_samples: int = 48, patch_size: Tuple[int, int, int] = (128, 128, 96)):
        base_xs = sorted(KITS_DIR.glob("*_x.npy"))[:36]
        xs = (base_xs * ((num_samples // len(base_xs)) + 1))[:num_samples]
        self.xs = [str(p) for p in xs]
        self.ys = [str(p).replace("_x.npy", "_y.npy") for p in xs]
        self.patch = patch_size

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, idx: int):
        vx = np.load(self.xs[idx], mmap_mode="r")
        vy = np.load(self.ys[idx], mmap_mode="r")
        _, d, h, w = vx.shape
        pd, ph, pw = self.patch

        rng = np.random.default_rng()
        d0 = 0 if d <= pd else int(rng.integers(0, d - pd + 1))
        h0 = 0 if h <= ph else int(rng.integers(0, h - ph + 1))
        w0 = 0 if w <= pw else int(rng.integers(0, w - pw + 1))

        cx = np.array(vx[0, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw], dtype=np.float32)
        cy = np.array(vy[0, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw], dtype=np.int64)
        if cx.shape != (pd, ph, pw):
            pad_spec = [
                (0, max(0, pd - cx.shape[0])),
                (0, max(0, ph - cx.shape[1])),
                (0, max(0, pw - cx.shape[2])),
            ]
            cx = np.pad(cx, pad_spec)
            cy = np.pad(cy, pad_spec)

        # Multi-window 3D CT filtering (CPU-intensive + high IPC tensor footprint)
        w_wide = scipy.ndimage.gaussian_filter(cx, sigma=1.1)
        w_soft = scipy.ndimage.gaussian_filter(np.clip(cx, -1.5, 1.5), sigma=0.8)
        w_organ = np.clip(w_wide, -0.5, 2.5)
        x3 = np.stack([w_wide, w_soft, w_organ], axis=0)
        return torch.from_numpy(x3), torch.from_numpy(cy)


class Compact3DUNet(nn.Module):
    """Strided-stem 3D U-Net (<250 MB VRAM on 128x128x96 3-window CT volumes, fast GPU step)."""

    def __init__(self, in_ch: int = 3, num_classes: int = 3, base: int = 8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, base, 3, stride=2, padding=1), nn.InstanceNorm3d(base), nn.ReLU(inplace=True),
            nn.Conv3d(base, base, 3, padding=1), nn.InstanceNorm3d(base), nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool3d(2)
        self.enc2 = nn.Sequential(
            nn.Conv3d(base, base * 2, 3, padding=1), nn.InstanceNorm3d(base * 2), nn.ReLU(inplace=True),
            nn.Conv3d(base * 2, base * 2, 3, padding=1), nn.InstanceNorm3d(base * 2), nn.ReLU(inplace=True),
        )
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.dec1 = nn.Sequential(
            nn.Conv3d(base * 3, base, 3, padding=1), nn.InstanceNorm3d(base), nn.ReLU(inplace=True),
        )
        self.head = nn.Conv3d(base, num_classes, 1)

    def forward(self, x):
        e1 = self.stem(x)
        e2 = self.enc2(self.pool(e1))
        d1 = self.dec1(torch.cat([self.up(e2), e1], dim=1))
        return self.up(self.head(d1))


# ---------------------------------------------------------------------------
# Isolated Single-Run Evaluator
# ---------------------------------------------------------------------------

class MemoryBudgetExceeded(RuntimeError):
    def __init__(self, measured_mb: float, budget_mb: float):
        super().__init__(f"Pipeline RAM {measured_mb:.1f} MB > Budget {budget_mb:.1f} MB (OOM!)")
        self.measured_mb = measured_mb
        self.budget_mb = budget_mb


def shutdown_dataloader(dl: Any):
    if dl is None:
        return
    it = getattr(dl, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        try:
            it._shutdown_workers()
        except Exception:
            pass


def run_epoch_with_metrics(
    loader: Any,
    model: nn.Module,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    use_amp: bool,
    gpu_repeat_steps: int,
    ram_budget_mb: float,
    enforce_oom: bool = True,
) -> Dict[str, Any]:
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    wait_ms_list: List[float] = []
    gpu_ms_list: List[float] = []
    peak_ram_mb = 0.0
    total_samples = 0
    batch_idx = 0

    torch.cuda.synchronize()
    t_ep_start = time.perf_counter()
    t_req = time.perf_counter()

    for x, y in loader:
        t_got = time.perf_counter()
        wait_ms_list.append((t_got - t_req) * 1000.0)

        if batch_idx % 2 == 0 or batch_idx == 1:
            mem = measure_pipeline_memory_mb()
            peak_ram_mb = max(peak_ram_mb, mem["pipeline_mb"])
            if enforce_oom and peak_ram_mb > ram_budget_mb:
                raise MemoryBudgetExceeded(peak_ram_mb, ram_budget_mb)

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        torch.cuda.synchronize()
        t_gpu0 = time.perf_counter()

        for _ in range(gpu_repeat_steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        torch.cuda.synchronize()
        t_gpu1 = time.perf_counter()
        gpu_ms_list.append((t_gpu1 - t_gpu0) * 1000.0)

        total_samples += int(x.shape[0])
        batch_idx += 1
        t_req = time.perf_counter()

    ep_sec = time.perf_counter() - t_ep_start
    mem_end = measure_pipeline_memory_mb()
    peak_ram_mb = max(peak_ram_mb, mem_end["pipeline_mb"])
    if enforce_oom and peak_ram_mb > ram_budget_mb:
        raise MemoryBudgetExceeded(peak_ram_mb, ram_budget_mb)

    w_steady = wait_ms_list[1:] if len(wait_ms_list) > 1 else wait_ms_list
    g_steady = gpu_ms_list[1:] if len(gpu_ms_list) > 1 else gpu_ms_list
    sum_w = float(np.sum(w_steady))
    sum_g = float(np.sum(g_steady))
    gpu_busy_pct = (sum_g / max(1e-6, sum_g + sum_w)) * 100.0

    return {
        "throughput": round(total_samples / max(1e-6, ep_sec), 2),
        "epoch_sec": round(ep_sec, 3),
        "avg_wait_ms": round(float(np.mean(w_steady)), 2),
        "avg_gpu_ms": round(float(np.mean(g_steady)), 2),
        "gpu_busy_pct": round(gpu_busy_pct, 1),
        "peak_ram_mb": round(peak_ram_mb, 1),
        "batches": batch_idx,
    }


def build_scenario(sc_id: str):
    device = torch.device("cuda:0")
    if sc_id == "S1_Vision2D_DataBound":
        samples = load_imagenette_samples(960)
        ds = RealJPEGDataset(samples, heavy_aug=True)
        model = tvm.mobilenet_v3_small(weights=None, num_classes=10).to(device)
        opt = optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
        return ds, model, nn.CrossEntropyLoss(), opt, True, 1, 64, 5, 1400.0
    elif sc_id == "S2_Vision2D_ComputeBound":
        samples = load_imagenette_samples(480)
        ds = RealJPEGDataset(samples, heavy_aug=False)
        model = tvm.resnet50(weights=None, num_classes=10).to(device)
        opt = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        # 2 inner compute steps per batch on AMP keeps VRAM < 700 MiB while making t_gpu ~ 174ms (Compute-Bound)
        return ds, model, nn.CrossEntropyLoss(), opt, True, 2, 16, 5, 1400.0
    elif sc_id == "S3_Medical3D_KiTS19_TightRAM":
        ds = KiTS19HighMemDataset(num_samples=48, patch_size=(128, 128, 96))
        model = Compact3DUNet(3, 3, base=8).to(device)
        opt = optim.AdamW(model.parameters(), lr=1e-3)
        return ds, model, nn.CrossEntropyLoss(), opt, True, 1, 2, 5, 600.0
    raise ValueError(f"Unknown scenario {sc_id}")


def run_isolated_single(sc_id: str, sys_key: str, out_file: Path, budget_override: float | None = None):
    ds, model, criterion, optimizer, use_amp, gpu_rep, batch_size, epochs, ram_budget_mb = build_scenario(sc_id)
    if budget_override is not None:
        ram_budget_mb = float(budget_override)
    device = torch.device("cuda:0")
    topo = detect_cpu_topology()
    n_logical = topo.num_logical_cpus

    epoch_logs: List[Dict[str, Any]] = []
    chosen_configs: List[str] = []
    oom_crashed = False
    oom_peak_mb = 0.0
    active_dl = None

    try:
        if sys_key == "Ours_SmartDataLoader":
            smart = SmartDataLoader(
                ds, batch_size=batch_size, shuffle=True, pin_memory=True, drop_last=True,
                ram_budget_mb=ram_budget_mb, warmup_batches=10, verbose=True,
            )
            active_dl = smart
            for ep in range(1, epochs + 1):
                cfg_str = f"W={smart.current_workers},P={smart.current_prefetch}"
                chosen_configs.append(cfg_str)
                m = run_epoch_with_metrics(
                    smart, model, criterion, optimizer, device, use_amp, gpu_rep, ram_budget_mb, enforce_oom=True
                )
                m["epoch"] = ep
                m["config"] = cfg_str
                epoch_logs.append(m)

        elif sys_key == "B0_Default_W0":
            dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
            active_dl = dl
            for ep in range(1, epochs + 1):
                chosen_configs.append("W=0")
                m = run_epoch_with_metrics(dl, model, criterion, optimizer, device, use_amp, gpu_rep, ram_budget_mb)
                m["epoch"] = ep
                m["config"] = "W=0"
                epoch_logs.append(m)

        elif sys_key == "B1_Naive_CPUCount":
            dl = DataLoader(
                ds, batch_size=batch_size, shuffle=True,
                num_workers=n_logical, prefetch_factor=2, persistent_workers=True,
                pin_memory=True, drop_last=True,
            )
            active_dl = dl
            for ep in range(1, epochs + 1):
                cfg = f"W={n_logical},P=2"
                chosen_configs.append(cfg)
                m = run_epoch_with_metrics(dl, model, criterion, optimizer, device, use_amp, gpu_rep, ram_budget_mb)
                m["epoch"] = ep
                m["config"] = cfg
                epoch_logs.append(m)

        elif sys_key == "B2_DLCache_RateMatch":
            w_cur, p_cur = 2, 2
            prev_w = -1
            dl = None
            for ep in range(1, epochs + 1):
                if dl is None or prev_w != w_cur:
                    shutdown_dataloader(dl)
                    dl = DataLoader(
                        ds, batch_size=batch_size, shuffle=True,
                        num_workers=w_cur, prefetch_factor=p_cur, persistent_workers=True,
                        pin_memory=True, drop_last=True,
                    )
                    active_dl = dl
                    prev_w = w_cur
                cfg = f"W={w_cur},P={p_cur}"
                chosen_configs.append(cfg)
                m = run_epoch_with_metrics(dl, model, criterion, optimizer, device, use_amp, gpu_rep, ram_budget_mb)
                m["epoch"] = ep
                m["config"] = cfg
                epoch_logs.append(m)
                if ep == 1:
                    est_single_fetch = (m["avg_wait_ms"] + m["avg_gpu_ms"]) * w_cur * 0.90
                    omega = math.ceil(est_single_fetch / max(1.0, m["avg_gpu_ms"]))
                    w_cur = max(1, min(n_logical, omega))

        elif sys_key == "B3_tfdata_Reactive":
            candidates = [1, 2, 4, 6, 8, 12]
            c_idx = 0
            prev_tput = 0.0
            for ep in range(1, epochs + 1):
                w_cur = candidates[c_idx]
                dl = DataLoader(
                    ds, batch_size=batch_size, shuffle=True,
                    num_workers=w_cur, prefetch_factor=2, persistent_workers=False,
                    pin_memory=True, drop_last=True,
                )
                active_dl = dl
                cfg = f"W={w_cur},P=2"
                chosen_configs.append(cfg)
                m = run_epoch_with_metrics(dl, model, criterion, optimizer, device, use_amp, gpu_rep, ram_budget_mb)
                m["epoch"] = ep
                m["config"] = cfg
                epoch_logs.append(m)
                shutdown_dataloader(dl)
                if m["avg_wait_ms"] > 3.5 and m["throughput"] >= prev_tput * 0.97 and c_idx + 1 < len(candidates):
                    prev_tput = m["throughput"]
                    c_idx += 1

        elif sys_key == "B4_Plumber_Static":
            # Fair single-worker probe (W=1, P=2 fixed) so Plumber's static LP runs before scaling
            dl_probe = DataLoader(
                ds, batch_size=batch_size, shuffle=True,
                num_workers=1, prefetch_factor=2, persistent_workers=False,
                pin_memory=True, drop_last=True,
            )
            active_dl = dl_probe
            chosen_configs.append("W=1,P=2")
            m1 = run_epoch_with_metrics(dl_probe, model, criterion, optimizer, device, use_amp, gpu_rep, ram_budget_mb)
            m1["epoch"] = 1
            m1["config"] = "W=1,P=2"
            epoch_logs.append(m1)
            shutdown_dataloader(dl_probe)

            per_w_ram = max(25.0, m1["peak_ram_mb"])
            max_w_ram = max(1, int(ram_budget_mb // per_w_ram))
            est_fetch = m1["avg_wait_ms"] + m1["avg_gpu_ms"]
            w_lp = min(n_logical, max_w_ram, max(1, math.ceil(est_fetch / max(1.0, m1["avg_gpu_ms"]))))

            dl_static = DataLoader(
                ds, batch_size=batch_size, shuffle=True,
                num_workers=w_lp, prefetch_factor=2, persistent_workers=True,
                pin_memory=True, drop_last=True,
            )
            active_dl = dl_static
            for ep in range(2, epochs + 1):
                cfg = f"W={w_lp},P=2"
                chosen_configs.append(cfg)
                m = run_epoch_with_metrics(dl_static, model, criterion, optimizer, device, use_amp, gpu_rep, ram_budget_mb)
                m["epoch"] = ep
                m["config"] = cfg
                epoch_logs.append(m)

    except MemoryBudgetExceeded as oom:
        oom_crashed = True
        oom_peak_mb = round(oom.measured_mb, 1)
        print(f"  [OOM VIOLATION] {sys_key}: {oom}")

    finally:
        if hasattr(active_dl, "_loader"):
            shutdown_dataloader(active_dl._loader)
        else:
            shutdown_dataloader(active_dl)

    if oom_crashed or not epoch_logs:
        last_cfg = chosen_configs[-1] if chosen_configs else "OOM"
        res = {
            "system": sys_key,
            "oom": True,
            "steady_throughput": 0.0,
            "total_time_sec": 0.0,
            "steady_gpu_busy_pct": 0.0,
            "steady_wait_ms": 0.0,
            "steady_gpu_ms": 0.0,
            "peak_ram_mb": max([oom_peak_mb] + [e["peak_ram_mb"] for e in epoch_logs]),
            "final_config": last_cfg,
            "epochs": epoch_logs,
        }
    else:
        steady = epoch_logs[2:] if len(epoch_logs) > 2 else (epoch_logs[1:] if len(epoch_logs) > 1 else epoch_logs)
        res = {
            "system": sys_key,
            "oom": False,
            "steady_throughput": round(float(np.mean([e["throughput"] for e in steady])), 2),
            "total_time_sec": round(float(np.sum([e["epoch_sec"] for e in epoch_logs])), 2),
            "steady_gpu_busy_pct": round(float(np.mean([e["gpu_busy_pct"] for e in steady])), 1),
            "steady_wait_ms": round(float(np.mean([e["avg_wait_ms"] for e in steady])), 2),
            "steady_gpu_ms": round(float(np.mean([e["avg_gpu_ms"] for e in steady])), 2),
            "peak_ram_mb": round(float(max(e["peak_ram_mb"] for e in epoch_logs)), 1),
            "final_config": chosen_configs[-1],
            "epochs": epoch_logs,
        }

    with open(out_file, "w") as f:
        json.dump(res, f, indent=2)


def run_ablation_single(which: str):
    device = torch.device("cuda:0")
    topo = detect_cpu_topology()

    if which == "topo":
        ds = RealJPEGDataset(load_imagenette_samples(960), heavy_aug=True)
        configs = [
            ("4W Pinned P-Cores\n(OMP=1, Ours)", 4, topo.p_core_groups, True),
            ("4W Unpinned OS\n(OMP=1 Only)", 4, [], True),
            ("4W Unpinned OS\n(PyTorch Default)", 4, [], False),
            ("6W Mixed Ring\n(4P+2E, OMP=1)", 6, topo.p_core_groups + topo.e_core_groups[:2], True),
            ("4W Pinned E-Cores\n(OMP=1)", 4, topo.e_core_groups, True),
            ("12W All Logical\n(os.cpu_count())", 12, [], False),
        ]
        results = []
        for label, w, core_groups, cap_omp in configs:
            model = tvm.mobilenet_v3_small(weights=None, num_classes=10).to(device)
            crit = nn.CrossEntropyLoss()
            opt = optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
            init_fn = _WorkerAffinityInitializer(core_groups, cap_omp=cap_omp) if (core_groups or cap_omp) else None
            dl = DataLoader(
                ds, batch_size=64, shuffle=True, num_workers=w, prefetch_factor=2,
                persistent_workers=True, pin_memory=True, drop_last=True, worker_init_fn=init_fn,
            )
            ep_stats = []
            for _ in range(3):
                m = run_epoch_with_metrics(dl, model, crit, opt, device, True, 1, 4000.0, enforce_oom=False)
                ep_stats.append(m)
            shutdown_dataloader(dl)
            del dl
            gc.collect()
            torch.cuda.empty_cache()

            steady = ep_stats[1:]
            rec = {
                "policy": label.replace("\n", " "),
                "label": label,
                "workers": w,
                "throughput": round(float(np.mean([s["throughput"] for s in steady])), 2),
                "wait_ms": round(float(np.mean([s["avg_wait_ms"] for s in steady])), 2),
                "gpu_busy_pct": round(float(np.mean([s["gpu_busy_pct"] for s in steady])), 1),
                "peak_ram_mb": round(float(max(s["peak_ram_mb"] for s in steady)), 1),
            }
            print(f"  [Topo] {rec['policy']:<36} -> Tput={rec['throughput']:6.1f} img/s | Wait={rec['wait_ms']:5.1f}ms | RAM={rec['peak_ram_mb']:.0f}MB")
            results.append(rec)
        with open(RES_DIR / "ablation_hybrid_topology.json", "w") as f:
            json.dump(results, f, indent=2)

    elif which == "guard":
        ds = KiTS19HighMemDataset(num_samples=48, patch_size=(128, 128, 96))
        model = Compact3DUNet(3, 3, base=8).to(device)
        crit = nn.CrossEntropyLoss()
        opt = optim.AdamW(model.parameters(), lr=1e-3)

        smart = SmartDataLoader(
            ds, batch_size=2, shuffle=True, pin_memory=True, drop_last=True,
            ram_budget_mb=920.0, warmup_batches=8, verbose=True,
        )
        timeline = []
        for ep in range(1, 7):
            if ep == 4:
                smart.ram_budget_mb = 490.0
                print("  [External Spike @ Epoch 4] Co-located process consumed host RAM -> Budget dropped 920 -> 490 MB!")
            cfg_used = f"W={smart.current_workers},P={smart.current_prefetch}"
            active_budget = smart.ram_budget_mb
            m = run_epoch_with_metrics(smart, model, crit, opt, device, True, 1, 2500.0, enforce_oom=False)
            rec = {
                "epoch": ep,
                "config": cfg_used,
                "budget_mb": active_budget,
                "peak_ram_mb": m["peak_ram_mb"],
                "throughput": m["throughput"],
                "gpu_busy_pct": m["gpu_busy_pct"],
            }
            timeline.append(rec)
            print(f"  [Guard] Epoch {ep}: ({cfg_used}) | PeakRAM={m['peak_ram_mb']:.0f}MB / Budget={active_budget:.0f}MB | Tput={m['throughput']:.2f} vol/s")
        shutdown_dataloader(smart._loader)
        with open(RES_DIR / "ablation_rollback_guard.json", "w") as f:
            json.dump({"timeline": timeline, "decisions": [d.__dict__ for d in smart.decisions]}, f, indent=2)


def aggregate_repeats(sys_key: str, runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(runs)
    oom_runs = sum(1 for r in runs if r["oom"])
    ok_runs = [r for r in runs if not r["oom"]]
    cfgs = [r["final_config"] for r in runs]
    mode_cfg = max(set(cfgs), key=cfgs.count)
    all_oom = (len(ok_runs) == 0)

    def _mean_std(vals: List[float], nd: int = 2) -> Tuple[float, float]:
        if not vals:
            return 0.0, 0.0
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return round(m, nd), round(s, nd)

    tput_m, tput_s = _mean_std([r["steady_throughput"] for r in ok_runs], 2)
    ram_m, ram_s = _mean_std([r["peak_ram_mb"] for r in (runs if all_oom else ok_runs)], 1)
    gpu_busy_m, _ = _mean_std([r["steady_gpu_busy_pct"] for r in ok_runs], 1)
    wait_m, _ = _mean_std([r["steady_wait_ms"] for r in ok_runs], 2)
    gpu_ms_m, _ = _mean_std([r.get("steady_gpu_ms", 0.0) for r in ok_runs], 2)
    time_m, _ = _mean_std([r["total_time_sec"] for r in ok_runs], 2)

    return {
        "system": sys_key,
        "repeats": n,
        "oom_runs": oom_runs,
        "oom": oom_runs > (n / 2),
        "steady_throughput": tput_m,
        "steady_throughput_std": tput_s,
        "total_time_sec": time_m,
        "steady_gpu_busy_pct": gpu_busy_m,
        "steady_wait_ms": wait_m,
        "steady_gpu_ms": gpu_ms_m,
        "peak_ram_mb": ram_m,
        "peak_ram_std": ram_s,
        "final_config": mode_cfg,
        "runs": runs,
    }


def orchestrate_all(reuse_cached: bool = False, repeats: int = 1, skip_ablations: bool = False):
    scenarios = [
        ("S1_Vision2D_DataBound", "Scenario 1: 2D Vision Data-Bound (Imagenette2-320 + MobileNetV3 + Heavy Aug)", 1400.0),
        ("S2_Vision2D_ComputeBound", "Scenario 2: 2D Vision Compute-Bound (Imagenette2-320 + ResNet-50 + Light Aug)", 1400.0),
        ("S3_Medical3D_KiTS19_TightRAM", "Scenario 3: 3D Medical KiTS19 High-Memory (Tight 600 MB Budget)", 600.0),
    ]
    systems = [
        "B0_Default_W0",
        "B1_Naive_CPUCount",
        "B2_DLCache_RateMatch",
        "B3_tfdata_Reactive",
        "B4_Plumber_Static",
        "Ours_SmartDataLoader",
    ]

    all_results: Dict[str, Any] = {}
    flat_rows: List[Dict[str, Any]] = []

    for sc_id, sc_title, budget in scenarios:
        print("\n" + "#" * 76)
        print(f"### {sc_title} (repeats={repeats}, interleaved)")
        print("#" * 76)
        per_sys_runs: Dict[str, List[Dict[str, Any]]] = {s: [] for s in systems}

        for r in range(1, repeats + 1):
            print(f"\n  --- Repeat {r}/{repeats} ---")
            for sys_key in systems:
                out_f = TMP_DIR / f"{sc_id}__{sys_key}__r{r}.json"
                if not (reuse_cached and out_f.exists()):
                    if out_f.exists():
                        out_f.unlink()
                    cmd = [sys.executable, str(Path(__file__).resolve()), "--single", sc_id, sys_key, str(out_f)]
                    subprocess.run(cmd, check=True)
                    time.sleep(1.5)
                with open(out_f) as f:
                    per_sys_runs[sys_key].append(json.load(f))

        sc_res = []
        for sys_key in systems:
            res = aggregate_repeats(sys_key, per_sys_runs[sys_key])
            sc_res.append(res)
            oom_tag = f"OOM {res['oom_runs']}/{repeats}"
            status = (
                f"✖ {oom_tag}!"
                if res["oom"]
                else f"Tput={res['steady_throughput']}±{res['steady_throughput_std']} | GPU={res['steady_gpu_busy_pct']}% (step={res['steady_gpu_ms']}ms) | Wait={res['steady_wait_ms']}ms | {oom_tag}"
            )
            print(f"  ==> [{sys_key:<22}] Config=({res['final_config']:<9}) | PeakRAM={res['peak_ram_mb']:6.1f}±{res['peak_ram_std']:4.1f}MB | {status}")
            flat_rows.append({
                "scenario": sc_id,
                "ram_budget_mb": budget,
                "system": sys_key,
                "repeats": repeats,
                "oom_runs": res["oom_runs"],
                "oom": res["oom"],
                "final_config": res["final_config"],
                "steady_throughput": res["steady_throughput"],
                "steady_throughput_std": res["steady_throughput_std"],
                "steady_gpu_busy_pct": res["steady_gpu_busy_pct"],
                "steady_gpu_ms": res["steady_gpu_ms"],
                "steady_wait_ms": res["steady_wait_ms"],
                "peak_ram_mb": res["peak_ram_mb"],
                "peak_ram_std": res["peak_ram_std"],
                "total_time_sec": res["total_time_sec"],
            })
        all_results[sc_id] = {"title": sc_title, "ram_budget_mb": budget, "repeats": repeats, "results": sc_res}

    with open(RES_DIR / "poc_benchmark_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    with open(RES_DIR / "poc_benchmark_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)

    if not skip_ablations:
        print("\n=== Running Isolated Ablation A (Hybrid CPU Topology) ===")
        if not (reuse_cached and (RES_DIR / "ablation_hybrid_topology.json").exists()):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--ablation", "topo"], check=True)
        else:
            print("  [Cached] Reusing verified ablation_hybrid_topology.json")
        print("\n=== Running Isolated Ablation B (Dynamic Memory Spike Guard) ===")
        if not (reuse_cached and (RES_DIR / "ablation_rollback_guard.json").exists()):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--ablation", "guard"], check=True)
        else:
            print("  [Cached] Reusing verified ablation_rollback_guard.json")
    print("\n✅ Full PoC benchmark suite completed!")


def run_s3_budget_sweep():
    sc_id = "S3_Medical3D_KiTS19_TightRAM"
    budgets = [500.0, 600.0, 750.0, 950.0]
    systems = [
        "B0_Default_W0",
        "B1_Naive_CPUCount",
        "B2_DLCache_RateMatch",
        "B3_tfdata_Reactive",
        "B4_Plumber_Static",
        "Ours_SmartDataLoader",
    ]
    rows: List[Dict[str, Any]] = []
    for b in budgets:
        print(f"\n=== S3 Budget Sweep: Budget = {b:.0f} MB ===")
        for sys_key in systems:
            out_f = TMP_DIR / f"sweep_{int(b)}MB__{sys_key}.json"
            if out_f.exists():
                out_f.unlink()
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--single", sc_id, sys_key, str(out_f),
                "--budget-override", str(b),
            ]
            subprocess.run(cmd, check=True)
            with open(out_f) as f:
                res = json.load(f)
            status = "✖ OOM" if res["oom"] else f"Tput={res['steady_throughput']} vol/s"
            print(f"  [{int(b)} MB] {sys_key:<22} ({res['final_config']:<9}) | RAM={res['peak_ram_mb']:6.1f}MB | {status}")
            rows.append({
                "budget_mb": b,
                "system": sys_key,
                "oom": res["oom"],
                "final_config": res["final_config"],
                "steady_throughput": res["steady_throughput"],
                "peak_ram_mb": res["peak_ram_mb"],
            })
            time.sleep(1.0)
    with open(RES_DIR / "s3_budget_sweep.json", "w") as f:
        json.dump(rows, f, indent=2)
    with open(RES_DIR / "s3_budget_sweep.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\n✅ S3 Budget Sweep completed!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", nargs=3, metavar=("SCENARIO", "SYSTEM", "OUTFILE"))
    parser.add_argument("--budget-override", type=float, default=None)
    parser.add_argument("--ablation", choices=["topo", "guard"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--reuse-cached", action="store_true", help="Reuse existing isolated_runs JSONs if present")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--budget-sweep", action="store_true", help="Run S3 RAM budget sweep [500, 600, 750, 950] MB")
    args = parser.parse_args()

    if args.single:
        run_isolated_single(args.single[0], args.single[1], Path(args.single[2]), budget_override=args.budget_override)
    elif args.ablation:
        run_ablation_single(args.ablation)
    elif args.budget_sweep:
        run_s3_budget_sweep()
    else:
        orchestrate_all(reuse_cached=args.reuse_cached, repeats=args.repeats, skip_ablations=args.skip_ablations)


if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.set_start_method("fork", force=True)
    main()
