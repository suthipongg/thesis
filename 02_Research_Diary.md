---
tags:
  - diary
  - daily-log
---

# 📓 Research Diary & Daily Log

ไฟล์นี้ (research_diary.md) เอาไว้ใช้ **"จดบันทึกแบบไม่เป็นทางการ (Logbook)"** ครับ
เวลาทำธีสิส เรามักจะลืมว่า "อาทิตย์ที่แล้วเราแก้บั๊กอะไรไปนะ?" หรือ "ทำไมวันนั้นถึงตัดสินใจเปลี่ยนจาก Mobilenet เป็น ResNet18?" ไฟล์นี้คือที่สำหรับจดสิ่งเหล่านั้นครับ

## 📝 วิธีใช้งานแบบ Obsidian

แนะนำให้จดโดยใส่วันที่นำหน้าแบบนี้ (สร้างเป็น header ย่อย หรือ bullet point ไปเรื่อยๆ จากบนลงล่าง):

### 🗓️ 2026-06-23

- **สิ่งที่ทำ:** รันและวิเคราะห์ผลการทดลอง Experiment Scaling เพื่อหา Data Bottleneck
- **สิ่งที่ค้นพบ:**
  - เกิด GPU Starvation หนักมากถ้า Workers ต่ำ
  - ถ้า Data เล็กจะถูกดึงเข้า OS Page Cache (Dry run)
  - ถ้าใช้โมเดลช้าอย่าง ResNet18 คอขวดจะย้ายไปที่ Compute ต่อให้ใช้ W=2 ก็ตาม
- **อ้างอิงผลลัพธ์:** เข้าไปอ่านสรุปแบบเต็มได้ที่ [[experiment_summary]]
- **Next Step (แผนพรุ่งนี้):** อาจจะเริ่มลองแก้ Custom Sampler เพื่อปรับพารามิเตอร์แบบ On-the-fly ตามที่เขียนไว้ใน [[/01_Research_Idea.md|Research_Idea]]

---

### 🗓️ 2026-07-09

- **สิ่งที่ทำ:** อ่านเปเปอร์ 4 ฉบับ (tf.data, Plumber, CoorDL, Pollux) และหารือกับ LLM เรื่องข้อจำกัดเชิงสถาปัตยกรรมของ PyTorch DataLoader (GIL, IPC Overhead)
- **สิ่งที่ค้นพบ:**
  - การจูน `num_workers` ของ PyTorch กลางอากาศทำได้ยากเพราะ Overhead ของ Python Multiprocessing
  - วงการวิจัยส่วนใหญ่ไปใช้ C++ Drop-in replacement (FFCV, DALI) ซึ่งทำให้มี Learning Curve
  - เป็นช่องโหว่งานวิจัยที่ยอดเยี่ยมในการทำ Python-native Middleware ที่ปรับจูนข้าม Epoch หรือปรับระดับ Chunk ภายใน Shared Memory ได้โดยไม่ต้องรีสตาร์ท Process กลาง Epoch
- **อ้างอิงผลลัพธ์:** สร้างบันทึกความรู้ใหม่ไว้ที่ [[/01_Knowledge_Base/02_Notes/Data_Pipeline_Bottlenecks_and_PyTorch_Limitations.md|Data_Pipeline_Bottlenecks_and_PyTorch_Limitations]] และเพิ่มจุดเด่นเรื่อง Research Gap ใน [[/01_Research_Idea.md|Research_Idea]]
- **Next Step:** เริ่มออกแบบ Architecture ของ Middleware ตัวนี้ โฟกัสที่ Heuristic Rules หรือ Data Hint API เบื้องต้น

---

### 🗓️ 2026-08-05

- **สิ่งที่ทำ:** ประชุมอัปเดตความคืบหน้ากับอาจารย์ที่ปรึกษา และนำเปเปอร์ใหม่ที่ได้รับคำแนะนำ (MinatoLoader, DLCache, ConcurrentDataloader, Plumber) มาวิเคราะห์เชิงลึกเพื่อหาแนวทางออกแบบ Dynamic Auto-Tuner
- **สิ่งที่ค้นพบ (Insights):**
  - **การปรับจูนแบบไดนามิกเป็นไปได้และจำเป็น:** เปเปอร์เหล่านี้ยืนยันว่าการประเมินเพื่อหาจำนวน Worker แบบ Real-time สามารถทำได้อย่างแม่นยำด้วยคณิตศาสตร์ (เช่น สมการ $\omega$ ของ DLCache, และ Linear Programming ของ Plumber) โดยพิจารณาจาก "อัตราการดึงข้อมูล" (Arrival Rate) เทียบกับ "ความเร็วที่ GPU เทรน" (Service Rate)
  - **แสงสว่างสำหรับ Python-native:** ConcurrentDataloader ยืนยันว่าแม้ Python จะมีข้อจำกัดเรื่อง GIL แต่สำหรับงานโหลดข้อมูลที่เป็น I/O-bound การสลับไปใช้ Concurrency (Asyncio) หรือ Thread Pool ก็สามารถทะลวงคอขวดได้โดยไม่ต้องเปลี่ยนไปเขียน C++ แบบ Framework อื่นๆ
  - **ตัวแปรชี้วัด (Metrics) ที่ฉลาดขึ้น:** เราไม่ควรตั้งค่า Timeout แบบสุ่ม แต่ควรทำ Profiling (P75 ของ MinatoLoader) และการสลับ/แคชข้อมูลต้องคิด "ต้นทุนเวลาในการเตรียมข้อมูล" ร่วมด้วยเสมอ
- **อ้างอิงผลลัพธ์:** สรุปสาระสำคัญของแต่ละเปเปอร์พร้อมแนบไฟล์ PDF ต้นฉบับไว้ที่ [[/01_Knowledge_Base/02_Notes/Data_Pipeline_Bottlenecks_and_PyTorch_Limitations.md|Data_Pipeline_Bottlenecks_and_PyTorch_Limitations]]
- **ปัญหาที่เจอ:** ปัจจุบันเรามีหลายทฤษฎีในมือ (Gradient Descent, Linear Programming, Queuing Theory, สมการ $\omega$) ความท้าทายต่อไปคือการ "คัดเลือก" หรือ "ผสาน" สมการเหล่านี้ให้เหมาะสมกับเงื่อนไขฮาร์ดแวร์ของเรามากที่สุด (RAM จำกัด vs HPC)
- **Next Step:** นำสมการ/อัลกอริทึมเหล่านี้มากางเทียบกันเพื่อเลือก **Core Algorithm** และเริ่มร่างโครงสร้าง Architecture ว่าจะเสียบ Middleware ตัวนี้เข้ากับ `DataLoader` ของ PyTorch โดยไม่ให้กระทบโค้ดเดิมของผู้ใช้ได้อย่างไร

---

### 🗓️ 2026-09-12

- **สิ่งที่ทำ:** ประชุมอัปเดตและรับโจทย์ใหม่จากอาจารย์ที่ปรึกษา ( Taxonomy การทำ Auto-tune, เลือก Scope Strategy, วิเคราะห์ Case Study Weather Time-Series)
- **สิ่งที่ค้นพบ/ข้อสรุป:**
  - **Taxonomy:** จัดกลุ่มการ Auto-tune ออกเป็น 4 มิติ (Tuning Target, Control Mechanism, Hardware Environment, Data Access Pattern) และระบุตำแหน่งงานวิจัยของเราเป็น _Proactive Memory-Aware Auto-Tuning Middleware on Commodity Hardware_
  - **Scope Strategy:** เลือกแนวทาง **Hybrid / Pattern-Aware Adaptive Middleware** ที่ปรับพฤติกรรมอัตโนมัติตามขนาด Dataset และ RAM Budget (In-Memory Cache vs Sliding Prefetch Buffer Stream Read vs CPU Worker Scaling)
  - **Case Study Analysis (Weather Time-Series):** แก้ปัญหาความขัดแย้งระหว่างการอัด Dataset ทั้งหมดเข้า RAM (Cold Start นาน + เสี่ยง OOM) กับการอ่านทีละไฟล์ (I/O Bottleneck) ด้วยการใช้ **Dynamic Prefetch Buffer Window + Async Multi-Worker Reading** ในระดับ Middleware
- **อ้างอิงผลลัพธ์:** สร้างเอกสารวิเคราะห์และสรุปแบบละเอียดไว้ที่ [[/01_Knowledge_Base/02_Notes/AutoTuning_Taxonomy_and_Advisor_Feedback.md|AutoTuning_Taxonomy_and_Advisor_Feedback]]
- **Next Step:** นำแผนภาพ Taxonomy และ Hybrid Pattern-Aware Strategy ไปนำเสนออาจารย์ในรอบถัดไป และเริ่มร่าง Proof of Concept (PoC) สำหรับ Pattern Detection Module

---

### 🗓️ 2026-09-25

- **สิ่งที่ทำ:**
  1. จัดระเบียบลำดับขั้น (Lineage Tree & Layer Breakdown) ของเปเปอร์ทั้งหมด 27 ระบบ
  2. ตรวจสอบสายการอ้างอิง (Citation Origins) โดยสแกนข้อความภายในไฟล์ PDF ทั้งหมดจริง เพื่อระบุว่าเปเปอร์ไหนอ้างอิงถึงใครบ้างอย่างถูกต้อง
  3. ปรับโครงสร้างชื่อไฟล์ PDF ทั้งหมดเป็นชื่อมาตรฐานกระชับ (เช่น `CoorDL.pdf`, `Plumber.pdf`, `NVIDIA_DALI.pdf`) และแปลงหน้าเว็บ HTML ของ NVIDIA DALI เป็น PDF
  4. จำแนก Baseline ออกเป็น 3 ระดับหลัก (Standard Frameworks, SOTA Direct Auto-Tuners, Structural/Format Extensions) เพื่อเตรียมนำเสนออาจารย์ที่ปรึกษา
- **สิ่งที่ค้นพบ/ข้อสรุป:**
  - **Citation Matrix:** สแกนพบว่า `tf.data`, `Cachew`, และ `MinatoLoader` เป็นศูนย์กลางการถูกอ้างอิงของเปเปอร์ฝั่ง Auto-Tuning ในช่วงปี 2022-2026
  - **Baselines:** MinatoLoader (EuroSys '26) คือ SOTA Baseline หลักที่เราต้องเปรียบเทียบในแง่ RAM-Awareness บน Commodity Hardware
- **อ้างอิงผลลัพธ์:** อัปเดตตารางสรุปเปเปอร์ใน [[/01_Knowledge_Base/02_Notes/AutoTuning_Taxonomy_and_Advisor_Feedback.md|AutoTuning_Taxonomy_and_Advisor_Feedback]]

---

### 🗓️ 2026-09-26

- **สิ่งที่ทำ:** ประชุมอัปเดตกับอาจารย์ที่ปรึกษา (Advisor Meeting)
- **สิ่งที่ค้นพบ/ข้อสรุป (Key Takeaways):**
  - **RAM-Aware + Rollback = Minor Contribution:** อาจารย์ชี้ว่าสิ่งนี้เป็นแค่ Minor Contribution ต้องหาจุดแข็งหลักที่ใหญ่กว่า
  - **โอกาสหลัก 1 — Dynamic `prefetch_factor` Tuning:** MinatoLoader ไม่ได้ Auto-Tune `prefetch_factor` เลย มีแค่ `num_workers` — การ Joint Tune ทั้งคู่พร้อมกันคือ Research Gap ที่ชัดเจน
  - **โอกาสหลัก 2 — Unified Memory Architecture:** MinatoLoader ทดสอบบน HPC (VRAM แยก) ยังไม่เคยทดสอบบน Apple Silicon (Unified RAM/VRAM) ซึ่ง OOM Risk สูงกว่ามาก — เราสามารถเป็น First ได้
  - **Hardware เป้าหมาย:** Mac Mini M1 (16GB Unified Memory) เป็นตัวเลือกที่แนะนำเพราะ Unique positioning และ MinatoLoader ยัง Virgin อยู่บนสถาปัตยกรรมนี้
- **Research Positioning หลังประชุม:** เพิ่มจาก "Commodity HW (CUDA)" → "Commodity HW — รองรับทั้ง CUDA Discrete VRAM **และ** Unified Memory (Apple MPS)"
- **Open Questions:**
  - [ ] MPS Backend รองรับ DataLoader multi-worker ได้ Full หรือยัง?
  - [ ] จะ Implement Multi-Node Awareness หรือเป็นแค่ Future Work?
  - [ ] มี Mac Mini M1 ให้ทดสอบได้จริงหรือเปล่า?
- **Next Step:** ทดสอบ PyTorch MPS + DataLoader multi-worker บน Apple Silicon และเริ่ม PoC Architecture สำหรับ Joint Tuner (num_workers + prefetch_factor)

---

### 🗓️ 2026-10-17

- **สิ่งที่ทำ:**
  1. รัน Dual-Perspective Worker Scaling Sweep (Workers 1–8) เปรียบเทียบ **Mode A (With Validation Pause)** กับ **Mode B (Continuous Streaming)** บนฮาร์ดแวร์ Intel i5-12450HX (4 P-Cores + 4 E-Cores)
  2. จัดทำชุดกราฟสำหรับอัปเดตอาจารย์ที่ปรึกษา (Fig 1–7 และ Epoch 1 vs Epoch 2 comparison) ใน `3.4_worker_scaling_sweep/advisor_plots/`
- **สิ่งที่ค้นพบ (Insights):**
  - **C1/C2 (Dynamic Python Auto-tuning):** พบว่าการสร้าง/ฆ่า Worker Process กลางอากาศใน Python มี Process Spawn Overhead และ Sawtooth Reset ทำให้แพ้ Static Optimal (4 P-Core Workers)
  - **P-Core vs E-Core Scaling (Mode B):** สเกลดีมากช่วง W=1→4 (`4.08 → 15.05 img/s`) แต่ชะลอตัวเมื่อล้นไป E-Cores (W=5→8 ได้ `16.96 → 19.77 img/s`)
  - **Queue Saturation & IPC Lock Contention (Mode A):** ช่วง Validation นาน 5–10 นาที Workers ปั๊มข้อมูลจน `mp.Queue(maxsize=50)` เต็ม 50/50 ทำให้เกิด Thundering Herd เมื่อ GPU กลับมาดึงข้อมูล Wait Latency กระโดดจาก `1.7 ms` (W=1) เป็น `28.8 ms` (W=8) และ Throughput ตกจาก `31.0 → 20.6 img/s` (พิสูจน์ยืนยันด้วย Epoch 1 vs Epoch 2)
  - **MLPerf Validation Gap:** โค้ด MinatoLoader ต้นฉบับตั้ง `START_EVAL_AT=500` จึงเลี่ยง Validation ในช่วงแรก ไม่เคยเจอปัญหานี้
- **อ้างอิงผลลัพธ์:** [[final_thesis_results]]

---

### 🗓️ 2026-12-01

- **สิ่งที่ทำ:**
  1. บันทึก Feedback จากการประชุมอาจารย์ครั้งก่อน:
     - อาจารย์แนะนำว่าไม่จำเป็นต้อง Validate ทุก Epoch ตั้งแต่ต้น (ช่วงแรกโมเดลกำลังปรับปรุงตัวอยู่แล้ว) สามารถใช้ **Dynamic Validation Schedule** (ช่วงต้นห่าง ช่วงหลังค่อยถี่) เพื่อลดเวลารวมได้
     - อาจารย์เสนอให้ลองทดสอบบน **Unified Memory** ด้วย (ยังรอจัดหาจอ/อุปกรณ์)
  2. ทบทวนทิศทาง Thesis ใหม่เพื่อเตรียมอัปเดตอาจารย์สัปดาห์หน้า: ยึดแก่น **"Profile-Once / Lightweight Stateful Pipeline Optimization"** (ต่อยอดจากบทเรียนที่ C1 Dynamic Worker Scaling มี Python Overhead สูง)
  3. ตรวจสอบโค้ดต้นฉบับ `MinatoLoader` ([pytorch_loader.py](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/MinatoLoader/Minato/data_loading/pytorch_loader.py#L261-L270)) และออกแบบ + รัน **Experiment 3.5: Stateful Flag-Based Fast/Slow Routing**
- **สิ่งที่ค้นพบ (Breakthrough!):**
  - **จุดบอด 3 เด้งใน MinatoLoader เดิม:** การใช้ `ThreadPoolExecutor` + `timeout` แบบ Stateless ทำให้เกิด (1) Double Computation (ทำไปจน Timeout แล้วทิ้ง ให้ Slow Worker ทำใหม่), (2) Python Zombie Threads กิน CPU ฟรีในแบ็คกราวด์, และ (3) เกิดซ้ำซากทุก Epoch (ขณะที่ `timeout=2.0s` บน GitHub ไม่เคย Trigger เลยทำให้ 3 Slow Workers ว่างงาน 100%)
  - **Intrinsic Sample Slowness Proof:** บน KiTS19 ขนาดไฟล์ต่างกัน 6.1× (`40.8–250.0 MB`), ขนาดไฟล์สหสัมพันธ์กับเวลาประมวลผล **$r = 0.9336$**, เวลา Pass 1 vs Pass 2 สหสัมพันธ์ **$r = 0.9739$**, และ **P75 Slow-Sample Overlap = 100.0% (10/10 รูปเดิมเป๊ะ!)**
  - **Benchmark Results (4 Workers, 5 Epochs, Heavy Augmentation):**
    - `Original Minato (Fixed 2s)`: Steady-State `13.70 img/s` (Peak `14.19`), 0 Timeouts (Slow workers idle)
    - `Stateless P75 (Paper)`: Steady-State `13.26 img/s` (Peak `12.90`), **90 Timeouts**, **สูญเสีย CPU ฟรี 37.43 วินาที!**
    - `Stateful Flag Routing (Ours)`: Steady-State **`16.12 img/s`** (Peak E4–E5 **`17.97 img/s`**, **เร็วขึ้น +26.6% vs Original / +39.3% vs Stateless P75**), **0 Timeouts**, **Wasted CPU = 0.0s (-100%)**, ใช้ RAM เก็บ Flag เพียง **39 ไบต์**!
- **อ้างอิงผลลัพธ์:** [[experiment_summary|Exp 3.5 Stateful Flag Routing]] (`02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/experiment_summary.md`) และอัปเดตโครงสร้างใน [[AI_WORKSPACE_GUIDE]]
- **Next Step (ก่อนพบอาจารย์วันจันทร์หน้า):**
  - [ ] ทำ Simulation / Experiment เพิ่มเติมเรื่อง **Dynamic Validation Scheduling** (เทียบ Validate ทุก Epoch vs Progressive/Dynamic Validation) ตามคำแนะนำอาจารย์ เพื่อโชว์การลด Total Time-to-Train
  - [ ] เตรียมสไลด์อัปเดตอาจารย์วันจันทร์หน้า (รวมแก่น Profile-Once: Startup P-Core Worker + Stateful Flag Routing + Dynamic Validation)

---

### 🗓️ 2026-12-04

- **สิ่งที่ทำ:**
  1. ออกแบบและรัน **Experiment 3.6: Dynamic Validation Scheduling** บน Real 25-Epoch 3D UNet Training Trace (ใช้ Stateful Flag Minato 4W) ร่วมกับค่าเวลา Validation จริงที่วัดได้ (`581.3s ± 4.0s` จาก $n=22$ รอบใน Exp 3.4)
  2. เปรียบเทียบ 4 นโยบาย: `Fixed K=1`, `Fixed K=5`, `Progressive (Coarse→Fine)`, และ `Loss-Aware Adaptive` ทั้งบน Real 25 Epochs และ 100-Epoch Realistic Medical Training Projection
  3. จัดทำเอกสารแผนอัปเดตอาจารย์ฉบับสมบูรณ์สำหรับประชุมวันจันทร์หน้า
- **สิ่งที่ค้นพบ (Insights):**
  - **Real 25-Epoch Trace:** Stateful Flag Minato 4W รักษาความเร็วเสถียรที่ `15.1–16.9 img/s` ตลอด 25 Epochs โดย Train Loss ลดจาก `0.7985 → 0.6232`
  - **Dynamic Validation Impact (25 Epochs):** `Progressive` ลดเวลาจาก `4.06 hr → 1.31 hr` (**-67.7%**) โดยยังคงตรวจครบ 5/5 Epochs สุดท้าย และ `Loss-Aware Adaptive` ปรับอัตโนมัติตามความชัน EMA Loss ลดเวลาลง **-59.7%**
  - **100-Epoch Full-Stack Speedup (Amdahl's Law):** การแก้เฉพาะ DataLoader ลดช่วง Train จาก `19.5m → 3.5m` (5.6×) แต่เมื่อทำ Co-Optimization ร่วมกับ `Progressive Dynamic Validation (10→5→2)` ลดเวลา End-to-End จาก **`16.55 hr → 3.46 hr` (เร็วขึ้นรวม `4.8×` ประหยัดไป `12.76 ชม.`)** พร้อมความละเอียดช่วง 20 Epochs สุดท้ายสูงกว่า `Fixed K=5` ถึง **2.5 เท่า** (`10/20` vs `4/20`)
- **อ้างอิงผลลัพธ์:** [[02_Experiments/3_minatoloader_baseline/3.6_dynamic_validation/experiment_summary|Exp 3.6 Dynamic Validation]] และ [[01_Knowledge_Base/02_Notes/Advisor_Update_2026_12_07|Advisor Update Brief (Dec 2026)]]
- **Next Step:** ประชุมอัปเดตอาจารย์วันจันทร์หน้าเพื่อยืนยัน Scope 3 เสาหลัก (Startup Worker + Stateful Flag Routing + Dynamic Validation) และตกลงเรื่องความจำเป็นของ Unified Memory

---

### 🗓️ 2026-12-07

- **สิ่งที่ทำ:** ประชุมอาจารย์ที่ปรึกษา นำเสนอ Exp 3.5 (Stateful Flag Routing) และ Exp 3.6 (Dynamic Validation)
- **Feedback จากอาจารย์:**
  - มองว่า MinatoLoader มีความไม่สมบูรณ์ (source code ไม่ครบตามที่ paper เคลม) จึงไม่ควรใช้เป็นฐานหลักเพียงตัวเดียว
  - ต้องนิยามให้ชัดก่อนว่า "ปัญหาที่เราจะแก้คืออะไร"
  - ถ้าจะแก้ปัญหาแนวเดียวกับ Minato (เวลา preprocessing ต่อ sample ไม่เท่ากัน เช่น ภาพแพทย์ วิดีโอ เสียง จนบล็อก GPU) ต้องสำรวจว่ามี paper อื่นแก้ปัญหานี้หรือไม่ และเปรียบเทียบหลายระบบ การเทียบกับ paper เดียวดูไม่ดี
  - อาจารย์ถามจำนวน citation ของ Minato — พบเพียง 1 รายการ (เพราะเพิ่งตีพิมพ์ 2026)
  - ครั้งหน้าให้เล่าตั้งแต่ต้นทั้งหมด (research journey) เพราะเว้นช่วงนาน
- **ข้อสังเกตของตัวเอง:**
  - เป้าหมายจริงคือ optimize training pipeline
  - จุดเริ่มต้นคือเคส cold start / โหลดข้อมูลช้าของงานพยากรณ์ (ลูกศิษย์อาจารย์อีกท่าน) ซึ่งสาเหตุหลักคือไม่ได้ตั้ง `num_workers` → เกิดไอเดีย auto-tune → ค้นไปเจอ MinatoLoader
  - แต่ปัญหาที่ Minato แก้ (per-sample preprocessing variability) เป็นคนละจุดกับปัญหาตั้งต้น (การตั้งค่า DataLoader ที่เหมาะกับเครื่อง)
- **Next Step:** ตัดสินใจทิศทาง และเตรียมเอกสารเล่า research journey ตั้งแต่ต้นสำหรับการประชุมครั้งถัดไป
  - **แผนตัดสินใจทิศทาง MVT ล่าสุด:** วิเคราะห์เปรียบเทียบแนวทาง A vs B แบบ Devil's Advocate และวางแผน Minimum Viable Thesis 8 สัปดาห์ไว้ที่ [[01_Knowledge_Base/02_Notes/MVT_Thesis_Decision_and_Roadmap|MVT Blueprint & Thesis Final Decision]]

1. สรุปเรื่อง MinatoLoader: ควรเอามาเทียบด้วยไหม?

ตัดออกจากตารางเปรียบเทียบหลักได้เลยครับ (เอาไปเขียนแค่ 1 ย่อหน้าใน บทที่ 2 Related Work พอ)

- เหตุผล:
  1. คนละโจทย์กัน: Minato เน้น Fast/Slow Queue แก้เรื่องขนาดข้อมูลไม่เท่ากัน ไม่ใช่ Auto-tuning พารามิเตอร์ num_workers + prefetch_factor ของ PyTorch
  2. อาจารย์ไม่ให้เครดิตอยู่แล้ว: โค้ดไม่สมบูรณ์ตามเปเปอร์ + มีแค่ 1 Citation ถ้ายังฝืนเอาไปวางเป็นคู่แข่งหลัก อาจารย์จะตั้งแง่ทันที

2. แล้วควรเทียบกับ Baseline ตัวไหน + ไอเดียอะไรที่จะทำให้เราชนะจริง?

5 Baselines ที่ตรงโจทย์ 100% และกรรมการยอมรับทุกคน (รันใน Python/PyTorch ได้หมด):

1. PyTorch Default (W=0) — ตัวแทนผู้ใช้ทั่วไป / เคสงานพยากรณ์ที่เจอ Cold-start & GPU รอ
2. Naive Heuristic (W = os.cpu_count(), P=2) — กฎที่คนส่วนใหญ่ใช้ตาม Docs/Blog (มักเกิด OOM/Swap หรือช้าเพราะล้นไป E-Cores)
3. Rate-Matching Formula (DLCache ISORC '23 / DS2 OSDI '18 style:
   W=⌈tfetch/tgpu⌉) — สายคณิตศาสตร์ที่มีเปเปอร์รองรับชัดเจน (จุดอ่อน: ไม่ดูเพดาน RAM, ไม่จูน prefetch_factor, ไม่แยก P/E-Core)
4. Reactive Hill-Climbing (tf.data-style Dynamic Tuner) — ปรับ Worker ตาม Throughput ย้อนหลัง (จุดอ่อน: ตาบอดเรื่อง RAM จนเสี่ยง OOM/Swap และถ้าปรับกลาง Epoch ใน Python จะติด Spawn Overhead)
5. Static Resource Model (Plumber MLSys '22 style) — คำนวณ Static ครั้งเดียว (จุดอ่อน: ไม่แยก P/E-Core และไม่มี Safety Rollback เมื่อโหลดเครื่องเปลี่ยน)
6. (+ เส้นอ้างอิง Manual Grid-Search Oracle เพื่อพิสูจน์ว่าวิธีเราหาค่าได้ใกล้เคียง 95–100% ของจุดดีที่สุดโดยไม่ต้องจูนมือ)

ไอเดียหลักที่ทำให้เรา "ชนะ" คู่แข่งข้างบนได้จริง (ไม่ใช่ล็อกแนวทางเปล่าๆ):

จุดขายของเราคือ Joint Optimization 3 อย่างพร้อมกัน ที่ 5 ตัวข้างบนขาดอย่างใดอย่างหนึ่งไปหมด:

1. Hybrid CPU Topology-Aware (P-Core First + os.sched_setaffinity): แยก P-Cores กับ E-Cores อัตโนมัติจาก /sys/devices/system/cpu/ แล้วผูก Worker ลง P-Cores ก่อน (ชนะ Heuristic / DLCache / Plumber ที่เหมาว่าทุกคอร์แรงเท่ากัน)
2. Proactive Joint RAM Budgeting (num_workers × prefetch_factor): วัด RAM ต่อ Worker และต่อ Batch จริงตอน Warmup เพื่อปรับแลกเปลี่ยน (W, P) ให้อยู่ใต้เพดาน RAM เสมอ (ชนะ tf.data-style / DLCache ที่ดันจน OOM หรือ Swap Thrashing บนเครื่อง 16GB)
3. Zero-Waste Warmup + Epoch-Boundary + Safety Rollback: โปรไฟล์แค่ 25 Batches แรกแล้วเปลี่ยนค่าตอนขึ้น Epoch 2 (ชนะ Mid-epoch Python Scaling ที่เสีย Spawn Overhead) พร้อม Rollback ทันทีถ้า Throughput ตก (การันตี Worst-case ไม่แย่กว่าเดิม)


---

### 🗓️ 2026-12-07 (ช่วงบ่าย — พัฒนาและรัน Proof-of-Concept `SmartDataLoader` สำเร็จครบสมบูรณ์)

- **สิ่งที่ทำ:**
  1. ทบทวนงานวิจัยสาย Data Pipeline Auto-Configuration ปี 2021–2026 ที่แก้โจทย์เดียวกันโดยตรง (ตัด `MinatoLoader` ออกจากการเป็น Baseline หลักตามข้อสรุปเรื่อง Problem Mismatch): `tf.data AUTOTUNE (PVLDB '21)`, `Plumber (MLSys '22)`, `DPT (arXiv '22)`, `DLCache (ISORC '23)`, `Cedar (PVLDB '24)`, และ `SPDL (Meta '25)`
  2. สร้างโฟลเดอร์การทดลองใหม่ `02_Experiments/4_smart_dataloader_poc/` และพัฒนา Python Drop-in Middleware `smart_dataloader.py` ที่ตรวจจับ P-Cores/E-Cores อัตโนมัติจาก `/sys/devices/system/cpu/` และวัดหน่วยความจำจริงระดับโพรเซส (`USS + Pss_Shmem`) จาก `/proc/<pid>/smaps_rollup`
  3. รันการทดลองจริงแบบ Isolated Subprocess เทียบ `SmartDataLoader` กับ 5 Baselines (`B0: Default W=0`, `B1: Naive CPU=12`, `B2: DLCache Rate-Matching`, `B3: tf.data-style Reactive`, `B4: Plumber Static LP`) บน 3 สถานการณ์ + 2 Hardware Ablations และจัดทำเอกสารบทพูดคุยกับอาจารย์ตั้งแต่ต้นจนจบ
- **สิ่งที่ค้นพบ (Key Empirical Insights):**
  - **S1 (2D Vision Data-Bound, Budget 1,400 MB):** `B1 (W=12)` เกิด OOM (`1,615.6 MB`); `SmartDataLoader` เลือก `(W*=4, P*=2)` พร้อมผูก Physical P-Cores แบบ 1-ต่อ-1 และจำกัด `OMP_NUM_THREADS=1` ทำความเร็วสูงสุด **`348.82 img/s`** (ชนะ `B2=303.07`, `B3=292.69`, `B4=288.89`, `B0=87.59`) และใช้ RAM ต่ำสุดในกลุ่ม Multi-worker (`614.1 MB`)
  - **S2 (2D Vision Compute-Bound, Budget 1,400 MB):** `SmartDataLoader` วัด $\omega = 0.13$ แล้วลดเหลือ `(W*=1, P*=2)` อัตโนมัติ เลี้ยง GPU เต็ม **`99.3%`** (`39.45 img/s`) โดยใช้ RAM เพียง **`117.3 MB`** (ประหยัด RAM ลง **84.3%** เทียบกับ `B1` ที่ผลาญ `745.7 MB`)
  - **S3 (3D Medical KiTS19 3-Window High-Memory, Tight Budget 600 MB):** ทุก Baseline ที่ล็อก `P=2` (`B1`, `B2`, `B3`, `B4`) เกิด **OOM Crash (`607–864 MB > 600 MB`)** ทั้งหมด มีเพียง `SmartDataLoader` ที่ปรับลด `P: 2→1` ร่วมเป็น `(W*=2, P*=1)` จนรอด OOM (`589.5 MB ≤ 600 MB`, พยากรณ์ล่วงหน้า `582 MB` คลาดเคลื่อนเพียง 1.3%) และทำความเร็ว **`17.46 vol/s`** (เร็วกว่า `B0 W=0` ที่ได้ `7.68 vol/s` ถึง **2.27 เท่า**)
  - **Hardware Ablations:** พิสูจน์ชัดว่า `4W Pinned P-Cores` (`337.7 img/s`) ชนะ `4W Unpinned OS` (`308.1 img/s`) และ `6W Mixed 4P+2E` (`293.9 img/s` — พิสูจน์คอขวด Round-Robin E-Core Straggler) รวมถึงระบบ Dynamic RAM Guard ลด `(W=3, P=1) → (W=1, P=2)` กด RAM ลงจาก `601 MB → 398 MB < 490 MB` ได้ทันทีเมื่อจำลองภาวะโปรแกรมอื่นแย่ง RAM
- **อ้างอิงผลลัพธ์:** [[02_Experiments/4_smart_dataloader_poc/experiment_summary|Exp 4 SmartDataLoader PoC]] และ [[01_Knowledge_Base/02_Notes/Advisor_Reset_Storyline|Advisor Reset Storyline]]
- **Next Step:** นำเอกสาร `Advisor_Reset_Storyline.md` และกราฟ `Fig 1`–`Fig 2` เข้าพบอาจารย์ที่ปรึกษาเพื่อเล่า Research Journey ตั้งแต่จุดเริ่มต้นและขอเคาะล็อกขอบเขตวิทยานิพนธ์ (Scope Lock)
