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
