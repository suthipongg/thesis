---
tags:
  - thesis-decision
  - mvt
  - roadmap
  - auto-tuning
aliases:
  - MVT Blueprint
  - Thesis Final Decision
date: 2026-12-07
---

# 🎯 Minimum Viable Thesis (MVT) Decision & Execution Blueprint

> **Parent MOC:** [[00_Master_Dashboard]] | **Diary:** [[02_Research_Diary]] | **Core Idea:** [[01_Research_Idea]] | **Taxonomy:** [[01_Knowledge_Base/02_Notes/AutoTuning_Taxonomy_and_Advisor_Feedback|AutoTuning_Taxonomy]]
> **เป้าหมายสูงสุด:** เรียนจบไวที่สุด ผ่านเกณฑ์กรรมการสอบจริง บนทรัพยากรที่มีอยู่ตรงหน้า (`Intel i5-12450HX 4P+4E` · `RAM 16GB` · `RTX 3050 6GB`)

---

## 1. ตารางเปรียบเทียบแนวทาง A vs แนวทาง B (Devil's Advocate Evaluation)

- **แนวทาง A (โจทย์ตั้งต้น):** การปรับตั้งค่าพารามิเตอร์ PyTorch DataLoader อัตโนมัติ (`num_workers`, `prefetch_factor`, P-Core Affinity) แบบคำนึงถึงเพดาน RAM ล่วงหน้า (Proactive Memory- & Topology-Aware Auto-Configuration) บน Commodity Hardware
- **แนวทาง B (โจทย์ตาม MinatoLoader):** การจัดคิวแยกเลน Fast/Slow (Stateful Flagging) แก้ปัญหาข้อมูลแต่ละชิ้นใช้เวลาเตรียมข้อมูลไม่เท่ากัน (Per-Sample Preprocessing Variability)

| มิติการประเมิน | แนวทาง A: Auto-Config DataLoader (RAM + Hybrid CPU) | แนวทาง B: แก้ Per-Sample Variability (ต่อยอด Minato) | เหตุผลชี้ขาดแบบไม่อวย |
|---|:---:|:---:|---|
| **1. ความชัดเจนของ Research Gap** *(เขียนบทที่ 1–2 ให้กรรมการเชื่อ)* | **4.5 / 5** | **2.5 / 5** | **ทาง A:** ปัญหาสากลที่ทุกคนเจอ (`W=0` ช้า, `W=all_cores` แรมเต็ม OOM หรือติด E-Core) มีคลังเปเปอร์ 27 ฉบับ + ตาราง Taxonomy 22 ระบบพร้อมเขียนบทที่ 2 แล้ว<br>**ทาง B:** PyTorch 2.6+ เพิ่งออกพารามิเตอร์ `in_order=False` แก้ Head-of-Line Blocking ใน 1 บรรทัด! แถมการซ่อมโค้ด Minato (ที่มีแค่ 1 citation และโค้ดไม่ตรงปก) เสี่ยงถูกมองเป็นแค่ Bug-fix |
| **2. ความพร้อมของ Dataset, Codebase & Baselines** | **4.5 / 5** | **2.0 / 5** | **ทาง A:** ฮาร์ดแวร์ที่มี (`16GB RAM` + `4P+4E` + `RTX 3050 6GB`) ตรงโจทย์ 100%! รันเทียบ 5 Baselines ใน Python ได้ทันที (PyTorch Default, `os.cpu_count()`, Rate-matching $\omega$, Reactive Dynamic C1, MinatoLoader) และมีโค้ดจับเวลาใน `2_experiment_scaling` + `3.4` พร้อมแล้ว<br>**ทาง B:** ขาด Baseline คู่เทียบอย่างหนัก! DALI ต้องเขียน CUDA/C++ ใหม่และทำ VRAM 6GB แตก, Pecan อยู่บน TensorFlow Cluster, FFCV ไม่รองรับก้อน 3D SciPy |
| **3. ความคุ้มเวลาและแรงที่ใช้ Implement & Run** *(5 = จบไว ไม่บานปลาย)* | **4.0 / 5** | **2.0 / 5** | **ทาง A:** เขียน Python Middleware ครอบ `DataLoader` มาตรฐาน (~300 บรรทัด) จูนตอน Warmup + รอยต่อ Epoch ไม่ต้องแตะ C++ ไม่เจอบั๊ก Multiprocessing Deadlock รันครบใน 1–2 สัปดาห์<br>**ทาง B:** เสียเวลามหาศาลไปกับการพอร์ต/ปล้ำโค้ด Baseline ค่ายอื่น และต้องหา Dataset ใหญ่หลายโดเมน (แพทย์ + วิดีโอ + เสียง) มาพิสูจน์ |
| **4. ความปลอดภัยจากการโดนปัดตก / ติดหล่ม** *(5 = ปลอดภัยสุด)* | **4.5 / 5** *(ความเสี่ยงต่ำ)* | **1.5 / 5** *(ความเสี่ยงสูงมาก)* | **ทาง A:** มี Safety Rollback + RAM Guard การันตี Worst-case ไม่แย่กว่า PyTorch เดิมและไม่ OOM 100% กราฟชนะชัดเจน<br>**ทาง B:** อาจารย์ที่ปรึกษาออกปากเตือนแล้วเรื่องความน่าเชื่อถือของ Minato และการเทียบเปเปอร์เดียว มีโอกาสสูงที่จะโดนสั่งรื้อตอนใกล้สอบ |
| **คะแนนรวม (เต็ม 20)** | **🏆 17.5 / 20** | **⚠️ 8.0 / 20** | **ทาง A ชนะขาดทุกมิติสำหรับเป้าหมาย "จบไวและผ่านชัวร์"** |

---

## 2. จุดตาย (Red Flags) ที่ทำให้ติดหล่มเรียนไม่จบ

### 🚩 จุดตายของแนวทาง B
1. **Broken-Baseline Trap:** ผูกชะตาวิทยานิพนธ์ไว้กับโค้ด Prototype ที่ผู้แต่งเขียนไม่เสร็จและมี 1 Citation กรรมการจะตั้งแง่ว่าชนะเพราะอัลกอริทึมเราดี หรือเพราะโค้ดต้นฉบับเขาเขียนแย่
2. **`PyTorch in_order=False` Kill-Shot:** กรรมการถามคำเดียวว่า *"เทียบกับเปิด `DataLoader(in_order=False)` ที่มีใน PyTorch มาตรฐานหรือยัง?"* ถ้าชนะกันแค่ไม่กี่ % งานจะดูเสียเวลาทำเรื่องซับซ้อนเกินเหตุทันที
3. **Baseline Porting Hell:** อาจารย์บังคับเทียบหลายระบบ แต่คู่แข่งในโจทย์นี้ (DALI, Pecan) รันตรงๆ บน Laptop VRAM 6GB / PyTorch ไม่ได้ จะติดหล่มแก้ Environment จนไม่ได้เขียนเล่ม

### 🚩 จุดตายของแนวทาง A (ที่ต้องตัดไฟแต่ต้นลม!)
1. **Mid-Epoch Respawn Trap:** ห้ามฝืนสร้าง/ฆ่า Python Worker กลาง Epoch เด็ดขาด (เราพิสูจน์ใน Exp 3.3 แล้วว่า Overhead สูงจนช้าลง) $\to$ **แก้ด้วย Warmup Micro-Probe + Epoch-Boundary Reconfiguration**
2. **Phantom Hardware Trap (Unified Memory):** ห้ามเอาเครื่อง Mac Unified Memory ที่ยังไม่มีในมือมาเป็นเงื่อนไขหลักของหัวข้อ $\to$ **แก้ด้วยการใช้เครื่อง Laptop 16GB RAM + Hybrid 4P/4E ที่มีอยู่ตรงหน้าเป็นหลัก 100% โยน Unified Memory ไป Future Work**
3. **Triviality Trap ("ตั้ง `W=4` เองก็จบไหม?"):** ห้ามรันแค่ Workload เดียวที่ `W=4` ชนะเสมอ $\to$ **แก้ด้วยการจัด 3 Workloads (I/O-bound, Compute-bound, Memory-heavy 3D) ที่ค่าเหมาะสมเปลี่ยนไปคนละขั้ว และค่า `W=4..12` แบบเดิมทำเครื่อง OOM แครช!**
4. **Scope Creep Trap:** ห้ามทำ Custom NetCDF C++ Engine, Python 3.13t Free-threading, หรือปรับ `batch_size` $\to$ **ตัดทิ้งให้หมด!**

---

## 3. ฟันธงทิศทางสุดท้าย & Research Gap คมๆ 3 ประโยค

- **ฟันธง:** เลือก **แนวทาง A** ในชื่อกรอบงานวิจัย:
  > **"Proactive Memory- and Topology-Aware Auto-Configuration Middleware for PyTorch DataLoader on Commodity Hardware"**
- **Research Gap (3 ประโยคสำหรับบทที่ 1 และสไลด์คุยอาจารย์):**
  > *"ปัจจุบัน PyTorch DataLoader ยังกำหนดให้ผู้ใช้ต้องตั้งค่า `num_workers` และ `prefetch_factor` เอง ซึ่งการใช้กฎทั่วไปตามจำนวนคอร์ทั้งหมด (`os.cpu_count()`) มักก่อให้เกิดปัญหา Out-of-Memory (OOM) บนเครื่องคอมพิวเตอร์ทั่วไปที่มี RAM จำกัด (16–32 GB) และทำให้ประสิทธิภาพถดถอยเมื่อโพรเซสล้นไปยัง E-Cores บนซีพียูแบบไฮบริดยุคใหม่ ในขณะที่งานวิจัยด้าน Auto-tuning ที่มีอยู่ (เช่น `tf.data`, `Plumber`, `DLCache`, และ `MinatoLoader`) มุ่งเน้นเครื่องระดับ HPC หรือปรับจูนโดยไม่ประเมินเพดาน RAM ล่วงหน้าและไม่แยกแยะความต่างของ P-Core/E-Core วิทยานิพนธ์นี้จึงนำเสนอ Python Middleware แบบ Drop-in สำหรับ PyTorch ที่ทำ Micro-profiling วัดการใช้ RAM และอัตราเร็ว CPU/GPU ช่วงเริ่มต้น เพื่อเลือกคู่ค่า `(num_workers, prefetch_factor)` พร้อมผูก P-Core Affinity อัตโนมัติ โดยมีกลไก Safety Rollback การันตีความเสถียรและป้องกัน OOM บนฮาร์ดแวร์ทั่วไป"*

---

## 4. แผน Minimum Viable Thesis (MVT) เพื่อปิดเล่ม

### 4.1 ขอบเขตที่ทำ vs ขอบเขตที่ตัดทิ้ง
- **ทำแค่:** Python Drop-in Wrapper ครอบ `DataLoader` จูน 3 ตัวแปร (`num_workers`, `prefetch_factor`, `P-Core Affinity`) บน Single-Node Linux + CUDA
- **ตัดทิ้งไปบทที่ 5 (Future Work):** `batch_size` tuning, Mid-epoch worker killing/spawning, C++ custom format, Multi-node NFS, Unified Memory (Apple MPS)

### 4.2 วิธีแก้ปัญหา (Proposed Method — 4 โมดูลย่อย ~300 บรรทัด)
1. **Topology & RAM Inspector:** อ่าน `/sys/devices/system/cpu/` แยก Physical P-Cores ($C_P=4$) กับ E-Cores ($C_E=4$) อัตโนมัติ และอ่าน Free RAM กำหนดเพดานปลอดภัย $M_{\text{safe}} = 0.75 \cdot M_{\text{avail}}$
2. **Warmup Micro-Profiler (25 Batches แรกของ Epoch 1 ที่ $W_0=2, P_0=2$):** วัดเวลาเตรียมข้อมูล $t_{\text{fetch}}$, เวลาการ์ดจอ $t_{\text{gpu}}$, RAM ต่อ Worker $\Delta m_w$, และขนาด Batch $m_b$
3. **Constrained Rate-Matching Solver:** คำนวณ $W_{\text{ideal}} = \lceil t_{\text{fetch}} / t_{\text{gpu}} \rceil$ ภายใต้ข้อจำกัด $M_{\text{base}} + W(\Delta m_w + P \cdot m_b) \le M_{\text{safe}}$ และจัดลำดับความสำคัญให้ P-Cores ($W \le C_P$) พร้อมผูก `os.sched_setaffinity`
4. **Epoch-Boundary Apply & Safety Rollback:** ปรับค่าตอนขึ้น Epoch 2 (ไร้ Overhead กลาง Epoch) พร้อมมอนิเตอร์ RAM (ลดค่าทันทีถ้า RAM > 88%) และ Rollback อัตโนมัติถ้า Throughput ตกเกิน 5%

### 4.3 ชุดการทดลองขั้นต่ำ (5 Baselines × 3 Workloads × 4 Experiments)
- **5 Baselines (+ 1 Oracle):**
  1. `PyTorch Default (W=0)`
  2. `Common Heuristic (W=os.cpu_count()=12, P=2)`
  3. `Rate-Matching Only (DLCache/Plumber-style ω ไร้เพดาน RAM/P-Core)`
  4. `Reactive Mid-Run Scaling (tf.data / C1-style dynamic Python scaling)`
  5. `MinatoLoader (EuroSys '26)`
  6. *(เส้นอ้างอิง `Manual Grid-Search Oracle`)*
- **3 Workloads:**
  1. *Time-Series / Weather Grid Forecasting* (เคสตั้งต้น: NetCDF/Memmap กริดพยากรณ์อากาศ > RAM budget)
  2. *2D Vision Classification* (`MobileNetV3` Data-bound vs `ResNet-50` Compute-bound)
  3. *3D Medical Segmentation* (`3D-UNet` บน `KiTS19` 12GB ที่มีอยู่แล้ว — โหดทั้ง CPU และ RAM)
- **5 Metrics:** Throughput (`samples/s`), Total Time-to-Train (`s`), GPU Busy (`%`) & Wait (`ms`), Peak RAM (`GB`) & OOM Survival (`Pass/Crash`), Optimality Gap vs Oracle (`%`)

### 4.4 Roadmap 8 สัปดาห์สู่การสอบจบ
- **สัปดาห์ 1:** เล่า Research Journey ตั้งแต่ต้น + เคาะล็อก Scope MVT นี้กับอาจารย์ที่ปรึกษา
- **สัปดาห์ 2:** เขียนโค้ด `SmartDataLoader` (~300 บรรทัด) + Unit test บนเครื่อง
- **สัปดาห์ 3:** รวม Harness 3 Workloads × 5 Baselines ให้รันอัตโนมัติได้ในสคริปต์เดียว
- **สัปดาห์ 4:** รันเก็บผลครบ 4 การทดลอง (End-to-End & OOM, P/E-Core Affinity Ablation, Overhead vs Oracle, Rollback Stress Test) + พล็อตกราฟบทที่ 4
- **สัปดาห์ 5:** เขียนบทที่ 1–2 จากคลังโน้ต 27 เปเปอร์ที่มีอยู่แล้ว
- **สัปดาห์ 6:** เขียนบทที่ 3 (เอาผล Exp 2 และ Exp 3.3–3.4 มาเป็น Empirical Motivation นำเข้าสู่สถาปัตยกรรมระบบ)
- **สัปดาห์ 7:** เขียนบทที่ 4–5 (นำผล Exp 3.5 Stateful Flagging ไปใส่ใน Discussion / Future Extension สำหรับ Skewed Data ได้อย่างสวยงาม ไม่ทิ้งงานเก่า)
- **สัปดาห์ 8:** ส่งร่างเล่มให้อาจารย์ตรวจ + ซ้อมสไลด์สอบจบ
