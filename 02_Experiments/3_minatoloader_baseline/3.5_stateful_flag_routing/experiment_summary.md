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

## 📁 ไฟล์และสคริปต์ที่เกี่ยวข้อง
- [profile_sample_times.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/profile_sample_times.py)
- [run_flag_routing_benchmark.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/run_flag_routing_benchmark.py)
- [plot_flag_routing_results.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/plot_flag_routing_results.py)
- [sample_profile.csv](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/results/sample_profile.csv)
