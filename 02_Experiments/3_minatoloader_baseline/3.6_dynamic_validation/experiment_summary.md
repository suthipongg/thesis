---
tags:
  - experiment
  - dynamic-validation
  - pipeline-optimization
  - thesis
aliases:
  - Exp 3.6 Dynamic Validation
---

# ⏱️ Experiment 3.6: Dynamic Validation Scheduling (End-to-End Pipeline Co-Optimization)

> **Parent MOC:** [[00_Master_Dashboard]] | **Diary:** [[02_Research_Diary]] | **Prev Exp:** [[02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/experiment_summary|Exp 3.5 Stateful Flag Routing]]
> **Hardware:** Intel Core i5-12450HX (4P + 4E Cores) · NVIDIA RTX 3050 6GB · **Measured 41-Case 3D Sliding-Window Validation:** `581.3s ± 4.0s` (`9.69 min/eval`, $n = 22$ runs from Exp 3.4)

---

## 1. แรงจูงใจ (Amdahl's Law & Advisor Feedback)
- ในงาน 3D Medical Segmentation (KiTS19) 1 Training Epoch ใช้เวลาเพียง ~`2.3 วินาที` (ด้วย Stateful Flag Minato 4W) แต่ **1 Validation (41 เคส 3D Sliding Window) ใช้เวลาถึง `9.69 นาที` (`581.3 วินาที`)**
- หาก Validate ทุก Epoch (`Fixed K=1`) เวลา Validation จะกินสัดส่วนกว่า **99% ของเวลารวม** (ต่อให้เร่ง DataLoader เร็วขึ้น 5 เท่า เวลารวมก็แทบไม่ลดลงตามกฎของ Amdahl!)
- ขณะที่การข้ามไป Validate ที่ Epoch 500 แบบ MLPerf Minato ก็เสี่ยงเกินไปในงานจริง และการเว้นคงที่ (`Fixed K=5`) จะพลาดจุด Peak Dice ในช่วงท้ายที่โมเดลกำลังลู่เข้า
- **แนวทางตามคำแนะนำอาจารย์:** ใช้ **Dynamic Validation Schedule** — ช่วงต้นที่ Loss กำลังลดลงเร็วให้ Validate ห่างๆ แล้วค่อยปรับมาถี่ขึ้นในช่วงท้ายที่โมเดลเริ่มลู่เข้า

---

## 2. ผลการทดลองบน Real 25-Epoch 3D UNet Training Trace

![Dynamic Validation on Real Loss Curve](./results/plots/fig1_dynamic_val_schedule_on_loss.png)

| Validation Policy (25 Real Epochs) | จำนวนครั้งที่ Validate | เวลารวม (ชม.) | ประหยัดเวลา vs K=1 | Late-Phase Checks (5 Epochs สุดท้าย) |
|---|:---:|:---:|:---:|:---:|
| **Fixed K=1 (Every Epoch)** | 25 | 4.06 hr | 0.0% | 5 / 5 |
| **Fixed K=5 (Static Skip)** | 5 | 0.83 hr | 79.6% | **1 / 5 (เสี่ยงพลาด Peak!)** |
| **Progressive (Coarse→Fine)** | 8 | **1.31 hr** | **67.7%** | **5 / 5 (100% ช่วงท้าย!)** |
| **Loss-Aware Adaptive (Ours)** | 10 | **1.63 hr** | **59.7%** | **3 / 5 (ปรับเองตามความชัน Loss)** |

---

## 3. การจำลอง 100-Epoch Realistic Medical Training & Full-Stack Speedup

![End-to-End Pipeline Speedup](./results/plots/fig2_end_to_end_pipeline_speedup.png)

| Policy (100 Epochs) | จำนวน Validate | เวลารวม (ชม.) | ประหยัดเวลา vs K=1 | Late-20 Checks (Epochs 81–100) |
|---|:---:|:---:|:---:|:---:|
| **Fixed K=1 (Every Epoch)** | 100 | 16.22 hr | 0.0% | 20 / 20 |
| **Fixed K=5 (Static Skip)** | 20 | 3.30 hr | 79.6% | 4 / 20 |
| **Progressive (10→5→2)** | 21 | **3.46 hr** | **78.6% (-12.76 hr)** | **10 / 20 (ละเอียดกว่า K=5 ถึง 2.5×!)** |
| **Progressive-Dense (10→5→1)** | 26 | **4.27 hr** | **73.7% (-11.95 hr)** | **15 / 20 (ตรวจทุก Epoch ใน 15 รอบท้าย!)** |

### ข้อสรุปเชิง Full-Stack (Amdahl's Law)
- **DataLoader Optimization อย่างเดียว (PyTorch 4W → Stateful Flag Minato 4W):** ลดเวลาช่วง Training 100 Epochs จาก `19.5 นาที` เหลือ `3.5 นาที` (**เร็วขึ้น 5.6×**)
- **Co-Optimization (+ Dynamic Validation Progressive 10→5→2):** ลดเวลา End-to-End 100 Epochs จาก **`16.55 ชม.` เหลือเพียง `3.46 ชม.` (เร็วขึ้นรวม `4.8×`!)** โดยยังคงความละเอียดของการตรวจ Checkpoint ช่วงท้ายสูงกว่า `Fixed K=5` ถึง **2.5 เท่า** และยังลดจำนวนครั้งที่ MinatoLoader ต้องเข้าสู่ภาวะ Idle Queue Saturation ลงเกือบ **80%** ด้วย!

---

## 📁 ไฟล์ที่เกี่ยวข้อง
- [run_dynamic_val_experiment.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.6_dynamic_validation/run_dynamic_val_experiment.py)
- [plot_dynamic_val.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.6_dynamic_validation/plot_dynamic_val.py)
- [dynamic_val_results.json](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.6_dynamic_validation/results/dynamic_val_results.json)
