---
tags:
  - experiment
  - minatoloader
  - stateful-routing
  - thesis
aliases:
  - Exp 3.5 Stateful Flag Routing
---

# 🚀 Experiment 3.5: Profile-Once Stateful Flag-Based Fast/Slow Routing

> **Parent MOC:** [[00_Master_Dashboard]] | **Diary:** [[02_Research_Diary]] | **Previous Baseline:** [[final_thesis_results]]
> **Hardware:** Intel Core i5-12450HX (4P + 4E Cores) · NVIDIA RTX 3050 6GB Laptop GPU · **Dataset:** KiTS19 3D CT (39 Train / 41 Val) · **Workers:** 4 (P-Core Sweet Spot) · **Workload:** Heavy 3D Augmentation (`ElasticDeformation` + `HeavyGaussianBlur` + `RandBalancedCrop`)

---

## 1. ปัญหาที่ค้นพบในโค้ดต้นฉบับ MinatoLoader (Motivation)

จากการตรวจสอบโค้ดต้นฉบับ [pytorch_loader.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/MinatoLoader/Minato/data_loading/pytorch_loader.py#L261-L270) พบข้อบกพร่องร้ายแรง 3 ประการในกลไก Fast/Slow Queue ของ MinatoLoader:

1. **Double Computation (คำนวณซ้ำ 2 รอบ):** Fast Worker นั่งประมวลผลรูปจนครบ `sample_timeout` พอเกินเวลาก็โยน `None` ทิ้ง แล้วส่งแค่ `idx` เข้า `slow_queue` ให้ Slow Worker เริ่มทำใหม่ตั้งแต่ต้น
2. **Python Zombie Threads:** `ThreadPoolExecutor` + `future.result(timeout=...)` ไม่สามารถสั่งหยุด Thread ที่กำลังรันอยู่ได้ Thread เดิมจึงยังกิน CPU รันจนจบในแบ็คกราวด์แล้วโยนผลลัพธ์ทิ้ง
3. **Stateless (ความจำเสื่อมทุก Epoch):** ไม่มีการจำว่ารูปไหนช้า ขึ้น Epoch ใหม่ก็ลองทำซ้ำและ Timeout ซ้ำทุก Epoch (ในขณะที่ค่า Default GitHub `timeout=2.0s` ใหญ่เกินไปจนไม่เคยทำงานเลย ทำให้ 3 Slow Workers นอนว่าง 100%)

---

## 2. หลักฐานเชิงประจักษ์: ความช้าเป็นคุณสมบัติประจำตัวของข้อมูล (Part 1)

![Sample Slowness Consistency](./results/plots/fig1_sample_slowness_consistency.png)

ผลจากการวัดเวลาประมวลผลรายรูปทั้ง 39 เคสติดต่อกัน 2 รอบ ([sample_profile_summary.json](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/results/sample_profile_summary.json)):
- **ขนาดไฟล์ต่างกัน 6.1 เท่า:** เล็กสุด `40.8 MB` vs ใหญ่สุด `250.0 MB`
- **สหสัมพันธ์ขนาดไฟล์ vs เวลาประมวลผล:** **$r = 0.9336$** (เพราะ `RandBalancedCrop` ต้องสแกนหา Connected Components บนก้อน 3D เต็มก่อน Crop)
- **ความสม่ำเสมอข้าม Epoch (Pass 1 vs Pass 2):** **$r = 0.9739$** และ **P75 Slow-Sample Overlap = 100.0% (10/10 รูปเดิมเป๊ะ!)**

---

## 3. ผลการเปรียบเทียบ: Original vs Stateless P75 vs Stateful Flag Routing (Part 2)

![Stateless vs Stateful Benchmark](./results/plots/fig2_stateless_vs_stateful_benchmark.png)

| Configuration (4 Workers, Continuous Mode) | Epoch 1 (img/s) | Steady-State Mean E2–E5 (img/s) | Peak E4–E5 (img/s) | Avg Wait E2–E5 (ms) | GPU Busy E2–E5 (%) | Total Timeouts (5 Epochs) | Total Wasted CPU (s) | Extra Flag Memory |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Original Minato (Fixed 2s)** | 11.65 | 13.70 | 14.19 | 83.6 | 42.9% | 0 *(Slow Workers Idle)* | 0.0 s | 0 B |
| **Stateless P75 Timeout (Paper)** | 6.31 | 13.26 | 12.90 | 87.3 | 42.4% | **90** | **37.43 s** | 0 B |
| **Stateful Flag Routing (Ours)** | **13.66** | **16.12 (+17.7% / +21.6%)** | **17.97 (+26.6% / +39.3%)** | **61.4** | **51.9%** | **0** | **0.0 s (-100%)** | **39 Bytes** |

### Key Takeaways สำหรับนำไปอัปเดตอาจารย์
1. **Stateless P75 (ตามทฤษฎีเปเปอร์) แย่กว่าเดิม!** เพราะเกิด Timeout ซ้ำซากถึง **90 ครั้งใน 5 Epochs** สูญเสียเวลา CPU ของ Fast Workers ไปฟรีๆ ถึง **37.43 วินาที** แถม Zombie Thread แย่ง CPU จน Throughput เฉลี่ยตกลงเหลือ `13.26 img/s`
2. **Stateful Flag-Based Routing (วิธีของเรา) ชนะขาดทุกมิติ:**
   - **Epoch 1:** จับเวลาจริงโดยไม่ตัด Timeout (`P75 = 420.6 ms`) แล้วปัก Flag รูปช้า `9/39` รูปลง Shared Memory `mp.Array('b', N)` ใช้แรมเพียง **39 ไบต์**
   - **Epoch 2–5:** เมื่อ Fast Worker เจอ `slow_flags[idx] == 1` โยนเข้า `slow_queue` ทันทีในระดับ $O(1)$ โดยไม่เสียเวลาลองทำ $\to$ **Wasted CPU ลดจาก 37.43s เหลือ 0.0s (ลด 100%)**
   - **Throughput พุ่งแตะ `17.91 – 18.02 img/s` ใน Epoch 4–5** (เร็วกว่า Original Minato **+26.6%** และเร็วกว่า Stateless P75 **+39.3%**) พร้อมลด GPU Wait Latency จาก `87.3 ms` เหลือ `45.9 – 47.9 ms`

---

## 4. สถิติเชิงลึก: สัดส่วนข้อมูลช้าใน Dataset และเวลาที่สูญเปล่าจากการคำนวณซ้ำ

![Dataset Imbalance & Statistical Tests](./results/plots/fig3_dataset_imbalance_and_stats.png)

![Duplicate-Work Waste Breakdown](./results/plots/fig4_duplicate_work_waste_breakdown.png)

### 4.1 สัดส่วนของข้อมูลช้าใน Dataset & ผลทดสอบทางสถิติ ($N = 39$)
- **สัดส่วนจำนวนข้อมูล vs สัดส่วนภาระคำนวณ (Pareto Imbalance):**
  - กลุ่มรูปช้า ($> P_{75}$) มีเพียง **10 / 39 รูป (`25.6%` ของ Dataset)** แต่กินเวลาคำนวณรวมถึง **4.48s จาก 10.92s (`41.0%` ของภาระ CPU ทั้ง Epoch!)**
  - กลุ่มรูปเร็ว (`29 / 39 = 74.4%`): ค่าเฉลี่ย `222.1 ± 46.1 ms` (Median `221.7 ms`)
  - กลุ่มรูปช้า (`10 / 39 = 25.6%`): ค่าเฉลี่ย `447.9 ± 100.6 ms` (Median `405.3 ms`) $\to$ **ช้ากว่ากลุ่มเร็ว `2.02×`**
- **การกระจายตัวและนัยสำคัญทางสถิติ:**
  - การกระจายเบ้ขวาชัดเจน: **Skewness = `1.37`**, **CV = `42.1%`**, **IQR = `127.2 ms`**
  - **Size vs Time:** Pearson $r = 0.9336$ ($p = 4.45 \times 10^{-18}$), Spearman $\rho = 0.9581$ ($p = 1.10 \times 10^{-21}$)
  - **Pass 1 vs Pass 2 Consistency:** Pearson $r = 0.9739$ ($p = 2.05 \times 10^{-25}$), Spearman $\rho = 0.9697$ ($p = 2.96 \times 10^{-24}$), **P75 Overlap = `100.0%`**
  - **ความแตกต่างกลุ่มช้า vs เร็ว:** Welch $t = 6.52$ ($p = 6.06 \times 10^{-5}$), Mann-Whitney $U = 290.0$ ($p = 1.68 \times 10^{-6}$), **Cohen's $d = 2.75$ (Effect Size ระดับสูงมาก)**
  - **ต้นตอเชิงโครงสร้าง:** ฟังก์ชัน `RandBalancedCrop` (สแกน Connected Components บนก้อน 3D เต็มก่อน Crop) กินเวลาถึง **`77.8%`** ในรูปช้า เทียบกับ `55.0%` ในรูปเร็ว (ส่วน 3D Heavy Aug หลัง Crop คงที่ ~100ms)

### 4.2 ปริมาณเวลาที่สูญเปล่าจากการคำนวณซ้ำ (5 Epochs, 4 Workers)
- **เวลา CPU ของ Fast Workers ที่เสียทิ้งก่อนตัด Timeout (Stateless P75):**
  - รวม 5 Epochs: เสียเวลาฟรี **`37.43 CPU-seconds`** จากงบ 4 Workers ทั้งหมด `70.16 CPU-seconds` = **`53.3%` ของเวลา CPU ทั้งหมด!** *(E1: `79.6%`, E2: `48.5%`, E3: `43.7%`, E4: `33.6%`, E5: `33.1%`)*
  - เฉพาะช่วง Steady-State (E2–E5): เสียเวลาฟรี **`18.26 CPU-seconds`** จาก `46.08 CPU-seconds` = **`39.6%` ของเวลา CPU ของ Fast Workers!** *(ยังไม่รวมเวลาที่ Python Zombie Thread รันต่อหลัง Timeout!)*
- **สัดส่วนของ Sample ที่ถูกเตะไปคำนวณซ้ำ 2 รอบ:**
  - รวม 5 Epochs: **`90 / 197` ครั้ง (`45.7%`)** — และช่วง Steady-State (E2–E5): **`44 / 133` ครั้ง (`33.1%`)** (สูงกว่าสัดส่วนรูปช้าจริง `25.6%` เพราะ Zombie Threads แย่ง CPU ทำให้รูปปานกลางพลอยหลุด Timeout ไปด้วย!)
- **ผลกระทบต่อเวลาเทรนจริง (Actual Wall-Clock Training Time, 5 Epochs):**
  - `Stateless P75`: **`17.54 s`** vs `Original Fixed 2s`: **`14.41 s`** vs **`Stateful Flag (Ours)`: `12.37 s`**
  - การตัดการคำนวณซ้ำลดเวลาเทรนรวม 5 Epochs ลงได้ทันที **`-29.5%` (`5.17 s`)** เทียบ Stateless P75 และ **`-14.1%` (`2.04 s`)** เทียบ GitHub เดิม!

---

## 📁 ไฟล์และสคริปต์ที่เกี่ยวข้อง
- [profile_sample_times.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/profile_sample_times.py)
- [run_flag_routing_benchmark.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/run_flag_routing_benchmark.py)
- [plot_flag_routing_results.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/plot_flag_routing_results.py)
- [plot_waste_and_stats.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/plot_waste_and_stats.py)
- [sample_profile.csv](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/results/sample_profile.csv)
