---
tags:
  - experiment
  - poc
  - smart-dataloader
  - auto-tuning
  - hybrid-cpu
  - memory-budgeting
aliases:
  - Exp 4 SmartDataLoader PoC
  - SmartDataLoader Proof of Concept
date: 2026-12-07
---

# 🧪 Experiment 4: Proof-of-Concept Benchmark — `SmartDataLoader` (Proactive Memory- and Topology-Aware Auto-Configuration Middleware)

> **Parent MOC:** [[00_Master_Dashboard]] | **Thesis Blueprint:** [[01_Knowledge_Base/02_Notes/MVT_Thesis_Decision_and_Roadmap|MVT_Thesis_Decision_and_Roadmap]] | **Advisor Storyline:** [[01_Knowledge_Base/02_Notes/Advisor_Reset_Storyline|Advisor_Reset_Storyline]] | **Diary:** [[02_Research_Diary]]
> **Code & Artifacts:** `smart_dataloader.py` · `run_poc_benchmark.py` · `plot_poc_results.py` · `results/poc_benchmark_summary.csv`

---

## 1. วัตถุประสงค์ของการทดลอง (Objective)

การทดลองนี้เป็น **Proof-of-Concept (PoC)** สำหรับวิทยานิพนธ์แนวทาง A (**Minimum Viable Thesis: Proactive Memory- and Topology-Aware Auto-Configuration Middleware for PyTorch DataLoader on Commodity Hardware**) โดยมีเป้าหมายเพื่อพิสูจน์บนฮาร์ดแวร์จริงว่า Middleware แบบ Python Drop-in (`SmartDataLoader`) สามารถปรับตั้งค่า `(num_workers, prefetch_factor)` ร่วมกับการผูกคอร์ซีพียูแบบ Hybrid (`P-Core` vs `E-Core`) และการคุมเพดานหน่วยความจำจริงระดับโพรเซส (`USS + IPC Shared Memory` จาก `/proc/<pid>/smaps_rollup`) ให้เอาชนะ **5 Baselines มาตรฐานสาย Auto-Tuning** ได้ครบทั้ง 3 สภาวะงาน (Data-Bound, Compute-Bound, และ High-Memory 3D Medical Volume) โดย **ตัด MinatoLoader ออกจากชุดคู่เทียบหลัก** เนื่องจากแก้คนละโจทย์วิจัย (Per-sample Skew Routing)

---

## 2. สภาพแวดล้อมฮาร์ดแวร์และวิธีวัดผล (Experimental Setup)

- **CPU (Hybrid Architecture):** `12th Gen Intel Core i5-12450HX` — **8 Physical Cores / 12 Logical CPUs** ประกอบด้วย:
  - **4 P-Cores (Performance, Golden Cove @ 4,400 MHz):** Logical CPUs `[0,1], [2,3], [4,5], [6,7]` (2 SMT Threads/Core)
  - **4 E-Cores (Efficiency, Gracemont @ 3,100 MHz):** Logical CPUs `[8], [9], [10], [11]` (1 Thread/Core)
- **GPU:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (PyTorch `2.5.1+cu121`, CUDA AMP)
- **Host RAM & Memory Accounting:** `16 GB DDR5` — วัดหน่วยความจำจริงของ Data Pipeline ด้วย `/proc/<pid>/smaps_rollup` ของทุก Worker Processes:
  $$M_{\text{pipeline}} = \sum_{i=1}^{W} \Big(\underbrace{\text{Private\_Clean}_i + \text{Private\_Dirty}_i}_{\text{Worker } \text{USS}_i} + \text{Pss\_Shmem}_i\Big) + \text{Pss\_Shmem}_{\text{main}}$$
  *(ขจัดปัญหาการนับซ้ำหน้าหน่วยความจำ Shared Copy-on-Write จากการ `fork()` ของ Linux ที่ทำให้ค่า `RSS` แบบเดิมเพี้ยน)*
- **Process Isolation:** ทุกคู่ `(Scenario, System)` ถูกรันใน Subprocess แยกขาดจากกัน 100% เพื่อไม่ให้มี `/dev/shm` หรือ Worker Processes ตกค้างข้ามการทดสอบ

### คู่เทียบทั้ง 5 Baselines + Proposed Method
1. **`B0: PyTorch Default (W=0)`** — โหลดข้อมูลบน Main Process (ตัวแทนผู้ใช้เริ่มต้น / กรณีศึกษา Cold-start)
2. **`B1: Naive Max-CPU Heuristic (W=os.cpu_count()=12, P=2)`** — กฎยอดนิยมในคู่มือทั่วไป ไม่คำนึงถึงเพดาน RAM และคอร์ E-Core
3. **`B2: DLCache-Style Rate-Matching`** *(Wang et al., ISORC '23)* — คำนวณ $W = \lceil t_{\text{fetch}} / t_{\text{gpu}} \rceil$ ที่ `P=2` คงที่ (ไม่ดูเพดาน RAM และไม่แยก P/E-Core)
4. **`B3: tf.data-Style Reactive Step-Tuner`** *(ดัดแปลงแนวคิด Feedback จาก Murray et al., PVLDB '21 ซึ่งต้นฉบับใช้ Gradient Descent บนแบบจำลองคิว M/M/1/k ใน C++ Thread Pool มาสู่การไต่ระดับ Worker Processes $W=1 \to 2 \to 4 \to \dots$ ตาม Latency/Throughput ต่อ Epoch)* — ปรับตามผลย้อนหลังโดยไม่มีเพดาน Host RAM ล่วงหน้า
5. **`B4: Plumber-Style Static Homogeneous LP`** *(Kuchnik et al., MLSys '22)* — คำนวณเพดาน Worker จากสัดส่วน RAM และคอขวดแบบ Static ที่ `P=2` คงที่ โดยสมมติว่าทุกคอร์ของ CPU แรงเท่ากัน (Unpinned)
6. **`Ours: SmartDataLoader`** — Drop-in Middleware ที่ผสาน **(a) Hybrid P-Core Affinity Pinning (`1 Worker / Physical P-Core`, `OMP_NUM_THREADS=1`)**, **(b) Proactive Joint `(W*, P*)` Constrained Rate-Matching จาก `smaps_rollup` Warmup 10 Batches แรก**, และ **(c) Epoch-Boundary Reconfiguration + Two-Tier RAM/Throughput Safety Guard**

---

## 3. ผลการทดลองหลักทั้ง 3 สถานการณ์ (Main 3-Scenario Benchmark Results)

![Fig 1: SmartDataLoader PoC 3-Scenario Dashboard](results/plots/fig1_poc_3scenarios_dashboard.png)

### ตารางสรุปผลการทดลองหลัก (1-Core First-Principles, 3 Interleaved Repeats, `mean ± std`, Isolated Subprocess Runs)

| สถานการณ์ (Scenario & Safe RAM Budget) | ระบบ (System) | ค่าที่ระบบเลือก `(W, P)` | สถานะ OOM (3 รอบ) | Steady Throughput (`mean ± std`) | GPU Busy (%) | Avg GPU Step (ms) | Avg Data Wait (ms) | Peak Pipeline RAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **S1: 2D Vision Data-Bound**<br>`Imagenette2-320 · MobileNetV3 + Heavy Aug`<br>*(960 Real ImageNet JPEGs, Batch=64, Budget=1,400 MB)* | `B0: Default` | `W=0` | Safe (`0/3`) | 144.89 ± 3.70 img/s | 10.5% | 44.18 | 379.18 | 76.0 |
| | `B1: Naive (CPU=12)` | `W=12, P=2` | **✖ OOM (`3/3`)** | *Crashed* | — | — | — | **1,646.8** *(max)* |
| | `B2: DLCache (Rate)` | `W=6, P=2` | Safe (`0/3`) | 418.13 ± 16.77 img/s | 94.3% | 39.53 | 2.66 | 1,118.9 ± 31.4 |
| | `B3: tf.data (Reactive)` | `W=6, P=2` | Safe (`0/3`) | 405.33 ± 14.84 img/s | 88.3% | 39.71 | 6.61 | 1,030.0 ± 43.1 |
| | `B4: Plumber (Fair W=1 Probe)` | `W=8, P=2` | **✖ OOM (`2/3`)** | *Crashed (2/3)* | — | — | — | **1,433.5** *(max)* |
| | **`Ours: SmartDataLoader`** | **`W*=4, P*=2` (P-Pinned)** | **Safe (`0/3`)** | **416.28 ± 9.29 img/s** | **71.4%** | **39.76** | **15.91** | **786.8 ± 21.4 (-29.7% vs B2)** |
| **S2: 2D Vision Compute-Bound**<br>`Imagenette2-320 · ResNet-50 AMP + Light Aug`<br>*(480 Real ImageNet JPEGs, Batch=16, Budget=1,400 MB)* | `B0: Default` | `W=0` | Safe (`0/3`) | 72.37 ± 0.29 img/s | 83.5% | 174.28 | 34.43 | 28.0 |
| | `B1: Naive (CPU=12)` | `W=12, P=2` | Safe (`0/3`) | 70.15 ± 0.08 img/s | 100.0% | 174.18 | 0.07 | 782.4 ± 8.5 |
| | `B2: DLCache (Rate)` | `W=2, P=2` | Safe (`0/3`) | 82.46 ± 0.16 img/s | 99.9% | 174.50 | 0.10 | 168.9 ± 5.4 |
| | `B3: tf.data (Reactive)` | `W=1, P=2` | Safe (`0/3`) | 81.63 ± 0.12 img/s | 99.9% | 174.58 | 0.10 | 103.2 ± 10.2 |
| | `B4: Plumber (Fair W=1 Probe)` | `W=2, P=2` | Safe (`0/3`) | 79.42 ± 0.17 img/s | 99.9% | 174.51 | 0.09 | 171.9 ± 3.9 |
| | **`Ours: SmartDataLoader`** | **`W*=1, P*=2` (P-Pinned)** | **Safe (`0/3`)** | **81.24 ± 0.17 img/s** | **98.7%** | **174.60** | **2.32** | **114.7 ± 7.2 (-85.3% vs B1)** |
| **S3: 3D Medical High-Memory**<br>`KiTS19 3-Window 3D-UNet`<br>*(128×128×96×3ch, 60MB/batch, Tight Budget=600 MB)* | `B0: Default` | `W=0` | Safe (`0/3`) | 11.00 ± 0.69 vol/s | 18.2% | 29.83 | 135.12 | 108.0 |
| | `B1: Naive (CPU=12)` | `W=12, P=2` | **✖ OOM (`3/3`)** | *Crashed* | — | — | — | **2,215.0** *(max)* |
| | `B2: DLCache (Rate)` | `W=2, P=2` | **✖ OOM (`3/3`)** | *Crashed* | — | — | — | **764.0** *(max)* |
| | `B3: tf.data (Reactive)` | `W=4, P=2` | **✖ OOM (`3/3`)** | *Crashed* | — | — | — | **1,099.0** *(max)* |
| | `B4: Plumber (Fair W=1 Probe)` | `W=1, P=2` | **⚠ OOM (`1/3`)** | 13.60 ± 0.41 vol/s | 25.1% | 29.89 | 88.89 | 311.4 ± 2.8 *(max 600.4)* |
| | **`Ours: SmartDataLoader`** | **`W*=2, P*=1` (Joint P↓)** | **Safe (`0/3`)** | **22.38 ± 0.20 vol/s (+64.6% vs B4)** | **52.1%** | **25.61** | **23.66** | **507.7 ± 25.8 (≤ 600 MB)** |

*(หมายเหตุ: ทดสอบแบบ 3 รอบสลับลำดับบนเครื่องที่ GPU ว่าง 100%, `B4 Plumber` โปรบเริ่มต้นที่ `W=1, P=2` อย่างยุติธรรมไม่ให้แครชตอนโปรบ และค่า Peak RAM ของระบบที่เกิด OOM แสดงค่า Peak สูงสุดที่ทำให้แครชจริง)*

### วิเคราะห์เจาะลึกทั้ง 3 สถานการณ์
1. **S1 (`Imagenette2-320` Data-Bound — ความเร็วเทียบเท่าสูงสุดแต่ใช้ RAM ต่ำกว่า 24–30% และ 0 OOM):**
   - `B1 (W=12)` แครช `3/3` (`1,646.8 MB`) และ `B4 (W=8)` แครช `2/3` (`1,433.5 MB`) เพราะไม่จำกัดเพดานตาม P-Cores
   - `B2 (W=6)` และ `B3 (W=6)` ขยายล้นเข้าไปใน E-Cores ต้องใช้ RAM ถึง `1,118.9 MB` และ `1,030.0 MB` ได้ความเร็ว `418.1 ± 16.8` และ `405.3 ± 14.8 img/s`
   - **`SmartDataLoader` (1-Core First-Principles)** หยุดที่เพดาน 4 P-Cores **`(W*=4, P*=2)`** ทำความเร็วได้ **`416.28 ± 9.29 img/s`** (เทียบเท่า `B2` ในระดับความคลาดเคลื่อน `0.4%` และนิ่งกว่าเกือบ 2 เท่า, เร็วกว่า `B3` และเร็วกว่า `B0` `2.87×`) โดยใช้ RAM เพียง **`786.8 ± 21.4 MB`** (**ประหยัด RAM 29.7% เทียบ `B2` และ 23.6% เทียบ `B3`**, `0/3 OOM`)
2. **S2 (`Imagenette2-320` Compute-Bound — ประหยัด RAM 85.3% ที่ความนิ่ง `±0.17 img/s`):**
   - เมื่อ $\omega = 0.14\text{–}0.15 \implies W_{\text{req}} = 1$, ระบบเลือก **`(W*=1, P*=2)`** ครบ `3/3` รอบ ทำความเร็ว **`81.24 ± 0.17 img/s`** (`GPU 98.7%`, เร็วกว่า `B1 = 70.15` ซึ่งโดน 12 Workers แย่ง CPU จนช้ากว่า `W=0` เสียอีก, และเร็วกว่า `B4 = 79.42`) โดยใช้ RAM **`114.7 ± 7.2 MB`** (**ประหยัด RAM `85.3%` หรือ `6.8×` เทียบ `B1` และ `33.3%` เทียบ `B4`**)
3. **S3 (3D Medical High-Memory 600 MB — ชนะ `B4 Plumber` ที่รอดชีวิตแบบแฟร์ขาดลอย `+64.6%`):**
   - เมื่อให้ `B4 Plumber` โปรบอย่างยุติธรรมที่ `W=1, P=2` ตัว `B4` สามารถรอดได้ `2/3` รอบโดยจำกัดตัวเองไว้ที่ `(W=1, P=2)` ได้ความเร็ว `13.60 ± 0.41 vol/s` (เพราะไม่ยอมลด `P`)
   - **`SmartDataLoader`** ใช้สมการ Producer-Consumer Queue $\widehat{M}(W,P) = M_{\text{shm,0}} + W m_{\text{uss}} + W(P+1) m_{\text{batch}}$ จาก Warmup `(W0=1, P0=1)` ลด `P: 2 → 1` เพื่อเปิด **`(W*=2, P*=1)`** รอดครบ `3/3` รอบ (`507.7 ± 25.8 MB ≤ 600 MB`) ทำความเร็ว **`22.38 ± 0.20 vol/s`** (**เร็วกว่า `B4` ถึง `+64.6%` และเร็วกว่า `B0` `2.03×`**)

---

### การทดสอบ Sensitivity: S3 RAM Budget Sweep (`500 / 600 / 750 / 950 MB`)

| เพดาน RAM (Budget) | `B0: Default` (`W=0`) | `B1: Naive` (`W=12,P=2`) | `B2: DLCache` (`P=2`) | `B3: tf.data` (`P=2`) | `B4: Plumber` *(Fair W=1 Probe, P=2)* | **`Ours: SmartDataLoader`** *(1-Core, W0=1,P0=1)* |
|---:|---|---|---|---|---|---|
| **500 MB** *(Ultra-Tight)* | `11.21 v/s` (108 MB) | ✖ OOM (1,095 MB) | ✖ OOM (559 MB) | ✖ OOM (509 MB) | `13.45 v/s` `(W=1,P=2)` (313 MB) | **`14.12 v/s` `(W=1,P=2)` — 317 MB** |
| **600 MB** *(Tight)* | `11.34 v/s` (108 MB) | ✖ OOM (960 MB) | ✖ OOM (706 MB) | ✖ OOM (930 MB) | `13.82 v/s` `(W=1,P=2)` (317 MB) | **`21.84 v/s` `(W=2,P=1)` — 493 MB (+58% vs B4)** |
| **750 MB** *(Moderate)* | `11.53 v/s` (108 MB) | ✖ OOM (1,248 MB) | ✖ OOM (838 MB) | ✖ OOM (777 MB) | `25.03 v/s` `(W=2,P=2)` (508 MB) | **`25.21 v/s` `(W=2,P=2)` — 671 MB** |
| **950 MB** *(Relaxed)* | `11.14 v/s` (108 MB) | ✖ OOM (2,072 MB) | ✖ OOM (965 MB) | ✖ OOM (985 MB) | `24.34 v/s` `(W=2,P=2)` (555 MB) | **`24.77 v/s` `(W=3,P=1)` — 707 MB** |

- **ผลชี้ขาด:** หลังเปลี่ยน Warmup Seed เป็น `(W0=1, P0=1)` และใช้สมการ First-Principles `SmartDataLoader` **รอด `0 OOM` ครบทั้ง 4 ระดับงบ (`500–950 MB`) และทำความเร็วสูงที่สุดอันดับ 1 ทุกระดับงบ** โดยเฉพาะที่งบตึง `600 MB` ที่การจูน `(W, P)` ร่วมกันช่วยดันความเร็วเหนือ `B4` ที่รอดชีวิตแบบแฟร์ถึง **`+58%`**

---

## 4. การทดลองแยกองค์ประกอบระดับฮาร์ดแวร์ (Hardware-Level Ablation Studies)

![Fig 2: Hybrid CPU Topology & Dynamic Memory Guard Ablations](results/plots/fig2_topology_and_safety_ablations.png)

### Ablation A: แยกตัวกวน `OMP_NUM_THREADS=1` vs Hybrid P-Core Pinning บนภาพจริง `Imagenette2-320` (Fig 2A)
ทดสอบบน `S1` (`Imagenette2-320`) บน `Intel i5-12450HX (4P + 4E)`:
- **`4W Pinned P-Cores (OMP=1, Ours)`:** **`522.4 img/s`** | `Wait = 4.1 ms` | `RAM = 786 MB`
- **`4W Unpinned OS (OMP=1 Only)`:** `469.5 img/s` (**ช้าลง `-10.1%`**, `Wait` พุ่งเป็น `15.2 ms` หรือ **`3.7×`**) — **พิสูจน์ชัดว่า `OMP=1` อย่างเดียวไม่พอ ความเร็วที่เพิ่มขึ้นมาจาก P-Core Affinity Pinning โดยตรง**
- **`4W Unpinned OS (PyTorch Default)`:** `484.2 img/s` (**ช้าลง `-7.3%`**) | `Wait = 9.2 ms` | `RAM = 818 MB`
- **`6W Mixed Ring (4P+2E, OMP=1)`:** `413.9 img/s` (**เพิ่ม Worker จาก 4 → 6 ตัวเข้าสู่ E-Cores แล้วช้าลงถึง `-20.8%`** พร้อมกิน RAM เพิ่ม `+47%` เป็น `1,153 MB` — ยืนยัน Round-Robin E-Core Straggler Effect บนภาพจริง!)
- **`4W Pinned E-Cores (OMP=1)`:** `280.6 img/s` (`Wait = 89.2 ms`, ช้ากว่า P-Cores **`-46.3%`**)
- **`12W All Logical (os.cpu_count())`:** `314.4 img/s` (**ช้าลง `-39.8%`** และผลาญ RAM พุ่งเป็น **`1,708 MB`** หรือ `2.17×`)

### Ablation B: Dynamic Host-RAM Spike Re-Solve ด้วยสมการแกนหลักตัวเดิม (Fig 2B)
จำลองงบ RAM ลดลงกะทันหันจาก **`920 MB → 490 MB`** ที่ Epoch 4 บน 3D KiTS19:
1. **Epoch 1 (Warmup `W0=1, P0=1`):** ใช้ RAM เพียง `293 MB` (`10.5 vol/s`)
2. **Epochs 2–3 (Optimal):** สมการแกนหลักเลือก `(W*=3, P*=1)` ทำความเร็ว **`22.4–24.7 vol/s`** ใช้ RAM `632–682 MB ≤ 920 MB`
3. **Epoch 4 (External RAM Spike):** งบลดเหลือ `490 MB` ขณะใช้ `670 MB` — ที่รอยต่อ Epoch 4 ระบบเรียก **สมการแกนหลักตัวเดิม** คำนวณใหม่ได้ `(3, 1) → (1, 2)` (ทำนาย `345 MB`)
4. **Epochs 5–6 (Safe Steady State):** RAM ลดเหลือ **`394–403 MB < 490 MB`** (0 OOM) ประคองความเร็วที่ `13.1–14.3 vol/s`
