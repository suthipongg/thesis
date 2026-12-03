"""
Experiment 3.5 (Part 1): Per-Sample Preprocessing Time & Consistency Profiler
=============================================================================
Measures exact preprocessing time (RandBalancedCrop + Heavy Augmentation) for
every training sample in KiTS19 across 2 consecutive passes (Epoch 1 & Epoch 2).

Goal:
1. Verify whether sample slowness is intrinsic (correlated with 3D CT volume size)
   and consistent across epochs (Pass 1 vs Pass 2).
2. Quantify exact wasted computation if a stateless timeout mechanism kicks slow
   samples to slow_queue every epoch.
"""

import os
import sys
import csv
import time
import json
from pathlib import Path
import numpy as np
from torchvision import transforms

SCRIPT_DIR = Path(__file__).resolve().parent
MINATO_DIR = (SCRIPT_DIR / "../MinatoLoader/Minato").resolve()
sys.path.insert(0, str(MINATO_DIR))
os.chdir(str(MINATO_DIR))  # Needed for evaluation_cases.txt

from data_loading.data_loader import get_data_split
from data_loading.pytorch_loader import (
    RandBalancedCrop, ElasticDeformation, HeavyGaussianBlur,
    RandFlip, Cast, RandomBrightnessAugmentation, GaussianNoise
)

DATA_DIR = "/home/mew/Desktop/mew/study/Master degree/thesis/00_datasets/kits19_preproc"
OUT_DIR = SCRIPT_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_heavy_train_transforms():
    return transforms.Compose([
        RandFlip(),
        Cast(types=(np.float32, np.uint8)),
        ElasticDeformation(alpha=1000, sigma=30),
        HeavyGaussianBlur(sigma_range=(1, 5)),
        RandomBrightnessAugmentation(factor=0.3, prob=0.1),
        GaussianNoise(mean=0.0, std=0.1, prob=0.1),
    ])


def main():
    x_train, x_val, y_train, y_val = get_data_split(DATA_DIR, num_shards=1, shard_id=0)
    print(f"Loaded {len(x_train)} training samples, {len(x_val)} val samples.")

    images_data = [np.load(f, mmap_mode="r") for f in x_train]
    labels_data = [np.load(f, mmap_mode="r") for f in y_train]

    rand_crop = RandBalancedCrop(patch_size=[64, 64, 32], oversampling=0.4)
    heavy_tf = get_heavy_train_transforms()

    records = []
    for idx in range(len(x_train)):
        fname = os.path.basename(x_train[idx])
        size_mb = os.path.getsize(x_train[idx]) / (1024 * 1024)
        shape = images_data[idx].shape

        pass_times = []
        crop_times = []
        aug_times = []

        for p in range(2):
            t0 = time.perf_counter()
            data = {"image": images_data[idx], "label": labels_data[idx]}
            data = rand_crop(data)
            t1 = time.perf_counter()
            for tf in heavy_tf.transforms:
                data = tf(data)
            t2 = time.perf_counter()

            crop_times.append((t1 - t0) * 1000.0)
            aug_times.append((t2 - t1) * 1000.0)
            pass_times.append((t2 - t0) * 1000.0)

        rec = {
            "idx": idx,
            "case": fname.replace("_x.npy", ""),
            "size_mb": round(size_mb, 2),
            "shape": str(shape),
            "pass1_crop_ms": round(crop_times[0], 1),
            "pass1_aug_ms": round(aug_times[0], 1),
            "pass1_total_ms": round(pass_times[0], 1),
            "pass2_crop_ms": round(crop_times[1], 1),
            "pass2_aug_ms": round(aug_times[1], 1),
            "pass2_total_ms": round(pass_times[1], 1),
        }
        records.append(rec)
        print(
            f"[{idx:02d}/{len(x_train)-1:02d}] {rec['case']} ({size_mb:5.1f} MB) | "
            f"Pass1: {rec['pass1_total_ms']:6.1f}ms (crop={rec['pass1_crop_ms']:5.1f}, aug={rec['pass1_aug_ms']:5.1f}) | "
            f"Pass2: {rec['pass2_total_ms']:6.1f}ms (crop={rec['pass2_crop_ms']:5.1f}, aug={rec['pass2_aug_ms']:5.1f})"
        )

    csv_path = OUT_DIR / "sample_profile.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # Compute summary stats
    sizes = np.array([r["size_mb"] for r in records])
    p1 = np.array([r["pass1_total_ms"] for r in records])
    p2 = np.array([r["pass2_total_ms"] for r in records])
    p1_crop = np.array([r["pass1_crop_ms"] for r in records])
    p2_crop = np.array([r["pass2_crop_ms"] for r in records])

    corr_size_p2 = float(np.corrcoef(sizes, p2)[0, 1])
    corr_p1_p2 = float(np.corrcoef(p1, p2)[0, 1])
    corr_crop = float(np.corrcoef(p1_crop, p2_crop)[0, 1])

    p75_p1 = float(np.percentile(p1, 75))
    p75_p2 = float(np.percentile(p2, 75))

    slow_p1 = set(np.where(p1 > p75_p1)[0].tolist())
    slow_p2 = set(np.where(p2 > p75_p2)[0].tolist())
    overlap = len(slow_p1 & slow_p2) / max(len(slow_p1), 1) * 100.0

    summary = {
        "num_train_samples": len(records),
        "size_mb_min": round(float(sizes.min()), 2),
        "size_mb_max": round(float(sizes.max()), 2),
        "pass1_ms_min": round(float(p1.min()), 1),
        "pass1_ms_median": round(float(np.median(p1)), 1),
        "pass1_ms_p75": round(p75_p1, 1),
        "pass1_ms_max": round(float(p1.max()), 1),
        "pass2_ms_min": round(float(p2.min()), 1),
        "pass2_ms_median": round(float(np.median(p2)), 1),
        "pass2_ms_p75": round(p75_p2, 1),
        "pass2_ms_max": round(float(p2.max()), 1),
        "corr_size_vs_time": round(corr_size_p2, 4),
        "corr_pass1_vs_pass2": round(corr_p1_p2, 4),
        "corr_crop_p1_vs_p2": round(corr_crop, 4),
        "p75_slow_overlap_pct": round(overlap, 1),
        "count_gt_2000ms_p1": int(np.sum(p1 > 2000)),
        "count_gt_2000ms_p2": int(np.sum(p2 > 2000)),
        "count_gt_p75_p1": len(slow_p1),
    }

    summary_path = OUT_DIR / "sample_profile_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SAMPLE PROFILE SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
