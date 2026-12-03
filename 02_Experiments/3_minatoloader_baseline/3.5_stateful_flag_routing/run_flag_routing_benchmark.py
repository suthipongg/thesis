"""
Experiment 3.5 (Part 2): Stateless Timeout vs Stateful Flag-Based Fast/Slow Routing
===================================================================================
Compares 3 configurations under identical Heavy Augmentation (4 Workers, 5 Epochs,
Continuous Streaming Mode B, Batch Size 2):

1. minato_fixed2s    : Original MinatoLoader GitHub code (hardcoded timeout=2.0s)
2. minato_stateless  : MinatoLoader Paper design (Stateless P75 Timeout every epoch
                       -> causes repeated timeouts, double computation, zombie threads)
3. minato_stateful   : OUR PROPOSED Stateful Flag-Based Routing (Profile-Once in Epoch 1
                       -> flags top-25% slowest samples in shared mp.Array('b', N)
                       -> Epochs 2-5 route flagged samples in O(1) directly to slow_queue
                       with ZERO wasted timeouts, ZERO double computation, ZERO zombie threads!)

All metrics are logged per-epoch to JSON/CSV for advisor presentation and thesis figures.
"""

import os
import sys
import csv
import json
import time
import argparse
import threading
import concurrent.futures
from pathlib import Path
from unittest.mock import patch

import psutil
import numpy as np
import torch
import torch.multiprocessing as mp
from torchvision import transforms

SCRIPT_DIR = Path(__file__).resolve().parent
MINATO_DIR = (SCRIPT_DIR / "../MinatoLoader/Minato").resolve()
sys.path.insert(0, str(MINATO_DIR))
os.chdir(str(MINATO_DIR))

from data_loading.data_loader import get_data_split
from data_loading.Asynchrnous_dataloader import AsynchronousLoader, data_stop_event, data_resume_event
from model.unet3d import Unet3D
from model.losses import DiceCELoss

DATA_DIR = "/home/mew/Desktop/mew/study/Master degree/thesis/00_datasets/kits19_preproc"
RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_heavy_train_transforms():
    from data_loading.pytorch_loader import (
        ElasticDeformation, HeavyGaussianBlur, RandFlip, Cast,
        RandomBrightnessAugmentation, GaussianNoise
    )
    return transforms.Compose([
        RandFlip(),
        Cast(types=(np.float32, np.uint8)),
        ElasticDeformation(alpha=1000, sigma=30),
        HeavyGaussianBlur(sigma_range=(1, 5)),
        RandomBrightnessAugmentation(factor=0.3, prob=0.1),
        GaussianNoise(mean=0.0, std=0.1, prob=0.1),
    ])


def make_instrumented_dataset(mode: str, x_train, y_train, slow_queue, slow_processed_queue,
                              p75_timeout_sec: float, counters: dict, slow_flags, sample_times, current_epoch):
    """
    Creates an instrumented PytTrain subclass for one of:
      - 'fixed2s'   : Original MinatoLoader with sample_timeout=2.0s
      - 'stateless' : Stateless P75 timeout every epoch (Minato paper design)
      - 'stateful'  : Profile-once Epoch 1 -> O(1) flag routing in Epochs 2+
    """
    from data_loading.pytorch_loader import PytTrain

    class InstrumentedPytTrain(PytTrain):
        def __init__(self, images, labels, sq, spq, **kwargs):
            with patch('data_loading.pytorch_loader.get_train_transforms', side_effect=get_heavy_train_transforms):
                super().__init__(images, labels, sq, spq, **kwargs)
            self.mode = mode
            self.p75_timeout_sec = p75_timeout_sec
            self.counters = counters
            self.slow_flags = slow_flags
            self.sample_times = sample_times
            self.current_epoch = current_epoch
            if self.mode == "fixed2s":
                self.sample_timeout = 2.0
            elif self.mode == "stateless":
                self.sample_timeout = p75_timeout_sec

        def __getitem__(self, idx):
            if self.mode in ("fixed2s", "stateless"):
                t0 = time.perf_counter()
                future = self.executor.submit(self._preprocess_sample, idx)
                try:
                    res = future.result(timeout=self.sample_timeout)
                    with self.counters["fast_done"].get_lock():
                        self.counters["fast_done"].value += 1
                    return res
                except concurrent.futures.TimeoutError:
                    wasted_ms = (time.perf_counter() - t0) * 1000.0
                    with self.counters["timeouts"].get_lock():
                        self.counters["timeouts"].value += 1
                    with self.counters["wasted_ms"].get_lock():
                        self.counters["wasted_ms"].value += wasted_ms
                    self.slow_queue.put(idx)
                    return None

            elif self.mode == "stateful":
                # Fast O(1) routing check — zero timeout waste, zero zombie threads!
                if self.slow_flags[idx] == 1:
                    with self.counters["flag_routed"].get_lock():
                        self.counters["flag_routed"].value += 1
                    self.slow_queue.put(idx)
                    return None

                # Epoch 1 (or unflagged fast sample): compute directly without ThreadPool timeout!
                t0 = time.perf_counter()
                res = self._preprocess_sample(idx)
                elapsed_sec = time.perf_counter() - t0

                # Record sample time for end-of-Epoch-1 P75 profiling
                if self.current_epoch.value == 1:
                    self.sample_times[idx] = elapsed_sec

                with self.counters["fast_done"].get_lock():
                    self.counters["fast_done"].value += 1
                return res

    return InstrumentedPytTrain(
        x_train, y_train, slow_queue, slow_processed_queue,
        patch_size=[64, 64, 32], oversampling=0.4, seed=42
    )


def run_single_mode(mode: str, num_workers: int, epochs: int, batch_size: int, p75_timeout_sec: float):
    print(f"\n{'='*70}")
    print(f"Running Mode: {mode} | Workers: {num_workers} | Epochs: {epochs} | P75={p75_timeout_sec*1000:.1f}ms")
    print(f"{'='*70}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x_train, _, y_train, _ = get_data_split(DATA_DIR, num_shards=1, shard_id=0)
    n_samples = len(x_train)

    slow_queue = mp.Queue()
    slow_processed_queue = mp.Queue()

    counters = {
        "timeouts": mp.Value("i", 0),
        "wasted_ms": mp.Value("d", 0.0),
        "flag_routed": mp.Value("i", 0),
        "fast_done": mp.Value("i", 0),
    }
    slow_flags = mp.Array("b", n_samples)       # 1 byte per sample!
    sample_times = mp.Array("d", n_samples)     # float64 per sample
    current_epoch = mp.Value("i", 1)

    train_dataset = make_instrumented_dataset(
        mode, x_train, y_train, slow_queue, slow_processed_queue,
        p75_timeout_sec, counters, slow_flags, sample_times, current_epoch
    )

    data_stop_event.clear()
    data_resume_event.set()
    train_loader = AsynchronousLoader(
        train_dataset, device=device, shards=1, sampler=None,
        batch_size=batch_size, shuffle=True, pin_memory=True,
        num_workers=num_workers, rank=0, slow_processed_queue=slow_processed_queue
    )

    model = Unet3D(1, 3, normalization="instancenorm", activation="relu").to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, use_softmax=True, layout="NCDHW", include_background=False).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.8, momentum=0.9)
    scaler = torch.cuda.amp.GradScaler()

    records = []
    prev_timeouts = 0
    prev_wasted = 0.0
    prev_routed = 0
    prev_fast = 0

    try:
        for epoch in range(1, epochs + 1):
            current_epoch.value = epoch
            model.train()
            epoch_start = time.time()
            total_wait = 0.0
            total_compute = 0.0
            cpu_samples = []
            ram_samples = []
            batch_idx = 0

            psutil.cpu_percent(interval=None)
            t_req = time.time()

            for img, lbl in train_loader:
                t_data = time.time()
                wait_s = t_data - t_req
                total_wait += wait_s

                img, lbl = img.to(device, non_blocking=True), lbl.to(device, non_blocking=True)
                torch.cuda.synchronize()
                t_gpu_s = time.time()

                optimizer.zero_grad()
                with torch.cuda.amp.autocast():
                    out = model(img)
                    loss = loss_fn(out, lbl)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                torch.cuda.synchronize()
                t_gpu_e = time.time()
                total_compute += (t_gpu_e - t_gpu_s)

                cpu_samples.append(psutil.cpu_percent(interval=None))
                ram_samples.append(psutil.virtual_memory().used / (1024 ** 3))
                batch_idx += 1
                t_req = time.time()

            epoch_time = time.time() - epoch_start
            throughput = (batch_idx * batch_size) / epoch_time if epoch_time > 0 else 0.0
            gpu_busy = total_compute / (total_compute + total_wait) if (total_compute + total_wait) > 0 else 0.0
            avg_wait_ms = (total_wait / batch_idx * 1000.0) if batch_idx > 0 else 0.0
            avg_cpu = float(np.mean(cpu_samples)) if cpu_samples else 0.0
            avg_ram = float(np.mean(ram_samples)) if ram_samples else 0.0

            ep_timeouts = counters["timeouts"].value - prev_timeouts
            ep_wasted = counters["wasted_ms"].value - prev_wasted
            ep_routed = counters["flag_routed"].value - prev_routed
            ep_fast = counters["fast_done"].value - prev_fast

            prev_timeouts = counters["timeouts"].value
            prev_wasted = counters["wasted_ms"].value
            prev_routed = counters["flag_routed"].value
            prev_fast = counters["fast_done"].value

            # At end of Epoch 1 in stateful mode: compute true P75 from observed sample_times and set flags once!
            if mode == "stateful" and epoch == 1:
                observed = [t for t in sample_times if t > 0]
                if observed:
                    dyn_p75 = float(np.percentile(observed, 75))
                    for i, t in enumerate(sample_times):
                        if t > dyn_p75:
                            slow_flags[i] = 1
                    print(f"  [Stateful Profiler] Epoch 1 P75 = {dyn_p75*1000:.1f}ms -> Flagged {sum(1 for v in slow_flags if v == 1)}/{n_samples} slow samples!")

            flagged_total = sum(1 for v in slow_flags if v == 1)

            rec = {
                "mode": mode,
                "epoch": epoch,
                "throughput_img_s": round(throughput, 2),
                "epoch_time_s": round(epoch_time, 3),
                "gpu_busy_pct": round(gpu_busy * 100.0, 1),
                "avg_wait_ms": round(avg_wait_ms, 1),
                "cpu_pct": round(avg_cpu, 1),
                "ram_gb": round(avg_ram, 2),
                "timeouts": ep_timeouts,
                "wasted_cpu_ms": round(ep_wasted, 1),
                "flag_routed": ep_routed,
                "fast_done": ep_fast,
                "flagged_samples": flagged_total,
            }
            records.append(rec)
            print(
                f"  Epoch {epoch}/{epochs}: Tput={rec['throughput_img_s']:5.2f} img/s | "
                f"Wait={rec['avg_wait_ms']:5.1f}ms | GPU={rec['gpu_busy_pct']:4.1f}% | "
                f"CPU={rec['cpu_pct']:4.1f}% | Timeouts={ep_timeouts:2d} (Wasted={ep_wasted:6.0f}ms) | "
                f"FlagRouted={ep_routed:2d} (Flagged={flagged_total})"
            )

    finally:
        data_stop_event.set()
        for p in getattr(train_loader, "producers", []):
            if p.is_alive():
                p.terminate()
        for w in getattr(train_dataset, "slow_workers", []):
            if w.is_alive():
                w.terminate()
        try:
            train_loader.queue.cancel_join_thread()
            slow_queue.cancel_join_thread()
            slow_processed_queue.cancel_join_thread()
        except Exception:
            pass

    out_json = RESULTS_DIR / f"run_{mode}.json"
    with open(out_json, "w") as f:
        json.dump(records, f, indent=2)
    print(f"Saved {out_json}")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["fixed2s", "stateless", "stateful"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--p75_ms", type=float, default=None)
    args = parser.parse_args()

    if args.p75_ms is not None:
        p75_sec = args.p75_ms / 1000.0
    else:
        summary_path = RESULTS_DIR / "sample_profile_summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                s = json.load(f)
            p75_sec = s["pass1_ms_p75"] / 1000.0
        else:
            p75_sec = 0.30

    run_single_mode(args.mode, args.workers, args.epochs, args.batch_size, p75_sec)


if __name__ == "__main__":
    mp.set_start_method("fork", force=True)
    main()
