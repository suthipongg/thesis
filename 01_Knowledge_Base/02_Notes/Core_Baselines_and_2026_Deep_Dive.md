---
tags:
  - study-guide
  - literature-review
  - baselines
  - smart-dataloader
  - forward-citations-2026
aliases:
  - Core Baselines and 2026 Deep Dive
  - User Review Study Guide
date: 2026-12-08
---

# 📖 คู่มือทำความเข้าใจระบบ `SmartDataLoader` และงานวิจัยเทียบเคียง (2021–2026)

> **Parent MOC:** [[00_Master_Dashboard]] | **Advisor Script:** [[01_Knowledge_Base/02_Notes/Advisor_Reset_Storyline|Advisor_Reset_Storyline]] | **PoC Report:** [[02_Experiments/4_smart_dataloader_poc/experiment_summary|Exp 4 SmartDataLoader PoC]]
> **วัตถุประสงค์ไฟล์นี้:** แยกเก็บรายละเอียดเชิงลึกไว้สำหรับให้ **คุณอ่านทำความเข้าใจทุกอย่างที่เราสร้างและเอามาเทียบ** (ไม่ปนกับสคริปต์สั้นๆ ที่เอาไปคุยกับอาจารย์) อ่านจบไฟล์นี้แล้วจะตอบคำถามกรรมการได้ทุกบรรทัด

---

## ส่วนที่ 1: ไส้ในของ `SmartDataLoader` รุ่น 1-Core First-Principles (สรุป 4 บล็อกของโค้ดจริง)

โค้ดทั้งหมดอยู่ใน `02_Experiments/4_smart_dataloader_poc/smart_dataloader.py` (**514 บรรทัด**, ไร้ Magic Numbers และไร้ Dead Code) แบ่งเป็น 4 ส่วนเรียงจากบนลงล่าง:

### บล็อกที่ 1: `detect_cpu_topology()` — ตรวจโครงสร้างซีพียูอัตโนมัติ (บรรทัด 69–123)

- **ทำงานยังไง:** อ่านไฟล์ระบบ Linux `/sys/devices/system/cpu/cpu*/topology/core_id` และ `cpufreq/cpuinfo_max_freq`
- **แยก P-Core vs E-Core ยังไง:** ถ้า `min_freq < max_freq` (`is_hybrid = True`) จะแบ่งกลุ่ม Physical Core ที่จุดกึ่งกลางความถี่ `0.5 * (max_f + min_f)` ออกเป็น `p_core_groups` และ `e_core_groups`
  - บนโน้ตบุ๊กทดสอบ (`Intel i5-12450HX`) ตรวจพบอัตโนมัติ: **4 P-Cores @ 4,400 MHz** (`[0,1], [2,3], [4,5], [6,7]`) + **4 E-Cores @ 3,100 MHz** (`[8], [9], [10], [11]`)
  - **ถ้าเอาไปรันบนเครื่อง Server (Xeon/EPYC):** ทุกคอร์ความถี่เท่ากัน → `is_hybrid = False` → `p_core_groups` รวมทุก Physical Core ของเครื่องอัตโนมัติ ไม่พัง
- **ทำไมต้องผูกคอร์ + จำกัด `OMP_NUM_THREADS=1` (`_WorkerAffinityInitializer`):**
  1. ผูก 1 Worker Process ต่อ 1 Physical P-Core ด้วย `os.sched_setaffinity` และกัน E-Cores ไว้ให้ OS daemons → Worker ไม่เด้งไปติด E-Core (ช้ากว่า 44.5%) และรักษา L2 Cache Locality
  2. บังคับ `OMP_NUM_THREADS=1` (`torch.set_num_threads(1)`) → ป้องกัน OpenMP แย่ง CPU กับ Main CUDA Loop (Ablation A บน `Imagenette2-320` แยกพิสูจน์แล้วว่า `4W Pinned P-Cores (OMP=1) = 522.4 img/s` ชนะ `4W Unpinned (OMP=1 Only) = 469.5 img/s` ถึง `+11.3%` ผลชนะมาจาก P-Core Pinning จริงไม่ใช่แค่ `OMP=1`)

### บล็อกที่ 2: `measure_pipeline_memory()` — แยกวัด `USS` กับ `Pss_Shmem` ตรงจาก Linux (บรรทัด 131–184)

- **ปัญหาของ `RSS` ทั่วไป:** เวลา PyTorch `fork()` Worker Processes ขึ้นมา หน้าหน่วยความจำของ `libtorch.so` / Python runtime ถูกแชร์แบบ Copy-on-Write (CoW) ถ้าบวก `RSS` ตรงๆ ตัวเลขจะบวมหลอก 3–5 เท่า
- **วิธี First-Principles ที่เราใช้:** อ่าน `/proc/<pid>/smaps_rollup` ของทุก Worker Process แล้ว **แยกเก็บ 2 ก้อนตามฟิสิกส์จริง (ไม่จับรวมแล้วเดาแยก):**
  - **`worker_uss_mb` (`Private_Clean + Private_Dirty`):** RAM ส่วนตัวของแต่ละ Worker Process (สเกลตาม $W$ ไม่ขึ้นกับ $P$)
  - **`ipc_shmem_mb` (`Pss_Shmem` ของ Workers + Main):** ฐาน CUDA/Runtime IPC + คิว Prefetch Batch ใน `/dev/shm` (สเกลตาม $W \cdot (P + 1)$)

### บล็อกที่ 3: Warmup `(W0=1, P0=1)` + 1-Core Closed-Form Solver (บรรทัด 376–492)

- **Epoch 1 (Warmup):** เริ่มด้วยค่าปลอดภัยต่ำสุด **`(W0=1, P0=1)`** (ลด RAM ช่วง Warmup ลงครึ่งหนึ่ง รอดแม้กระทั่งงบ `500 MB` บน 3D KiTS19!) ครอบ Dataset ด้วย `_ProfiledDatasetProxy` เพื่อจับเวลา `t_fetch` และ `t_gpu` และอ่าน `smaps_rollup` ครบ 10 Warmup Batches แรก
  - **สำคัญ:** ตั้งแต่ Epoch 2 เป็นต้นไป (`self.profiled == True`) ระบบส่ง `self.raw_dataset` ตรงเข้า `DataLoader` (ถอด Proxy ทิ้ง 100%) และเปิด `persistent_workers=True` จึง **ไร้ Overhead ระหว่างเทรน**
- **สมการพยากรณ์ RAM แบบ First-Principles (0 Magic Numbers):**
  $$\widehat{M}(W, P) = M_{\text{shm,0}} + W \cdot m_{\text{uss}} + W \cdot (P + 1) \cdot m_{\text{batch}} \le (1 - \epsilon) M_{\text{budget}}$$
  โดย $(P + 1)$ คือ **$P$ batches ในคิว IPC + $1$ batch ที่กำลังผลิต/ส่งมอบต่อ 1 Worker** (Little's Law ของ Producer-Consumer Pipeline), $m_{\text{batch}}$ วัดจากขนาด Tensor จริง, $M_{\text{shm,0}} = \max(0, \text{Pss\_Shmem}_0 - 2 m_{\text{batch}})$, และ $\epsilon = 0.10$ คือ Safety Headroom (พยากรณ์ `S3 @ 600MB` ได้ `495 MB` vs จริง `493 MB` คลาดเคลื่อนเพียง **0.4%**!)
- **วิธีตัดสินใจเลือก `(W*, P*)` บน Fast Physical Cores ($W \in \{1..C_{\text{fast}}\}, P \in \{1, 2\}$):**
  - คำนวณ $W_{\text{req}} = \lceil t_{\text{fetch}} / t_{\text{gpu}} \rceil$
  1. **งาน Compute-Bound (มี $W \ge W_{\text{req}}$ ที่เข้าใต้งบ):** เลือก $W^*$ **น้อยที่สุด** ที่อิ่มตัว GPU (S2 ลดเหลือ `W*=1` ประหยัด RAM `86.4%` เทียบ `W=12`)
  2. **งาน Data-Bound / RAM ตึง:** เลือก $W^*$ **มากที่สุด** ที่เข้าใต้งบ แล้วค่อยเลือก $P^*$ สูงสุดที่เข้าใต้งบ → ระบบยอมลด `P: 2 → 1` อัตโนมัติเพื่อรักษา `W*` ไว้ (S3 @ 600MB ได้ `W*=2, P*=1` เร็วกว่า `B4 Plumber` ที่รอดแบบแฟร์ถึง **`+64.6%`**!)

### บล็อกที่ 4: `_recheck_ram_budget()` — เรียกซ้ำสมการแกนหลักที่รอยต่อ Epoch (บรรทัด 493–514)

- **ไม่มีโลจิคซ้อนและไม่มี Dead Code (ตัด Tier-2 Rollback ทิ้งแล้ว):** ที่รอยต่อแต่ละ Epoch ระบบเช็กว่า RAM จริงเกินงบที่ใช้งานอยู่ไหม (รองรับทั้งงบกำหนดเองและอ่าน `psutil.virtual_memory().available` จริงจาก OS เมื่อไม่ระบุงบ) หากเกินจะเรียก **`_solve_optimal_config(budget)` ตัวเดิม** คำนวณ `(W*, P*)` ใหม่ใน 1 รอบ (พิสูจน์ใน Ablation B: กด RAM จาก `670 → 394 MB` ใต้เพดานใหม่ `490 MB` ได้ใน 1 รอบ)

---

## ส่วนที่ 2: เจาะลึก 6 เปเปอร์หลักในตารางเปรียบเทียบ (และวิธีทำเป็น Baseline `B0–B4`)

ไฟล์ PDF ทั้ง 6 ฉบับอยู่ใน `01_Knowledge_Base/01_Papers/` ครบทุกตัวแล้ว:

1. **`tf.data AUTOTUNE` (Murray et al., Google — PVLDB 2021 | PDF: `tf_data.pdf`)**
   - **ทำอะไร:** ใช้ **Gradient Descent บนแบบจำลองคิว M/M/1/k** เพื่อปรับจำนวน C++ Threads และขนาด Buffer อัตโนมัติใน TensorFlow
   - **จุดอ่อนเมื่อเทียบกับเรา:** ผูกกับ C++ Graph ของ TensorFlow และปรับแบบ Reactive ตาม Latency ย้อนหลังโดย **ไม่มีการคำนวณเพดาน Host RAM ล่วงหน้า**
   - **วิธีทำเป็น `B3_tfdata_Reactive` ใน `run_poc_benchmark.py`:** ไต่ระดับจำนวน Worker Processes (`1 → 2 → 4 → 6 → 8 → 12`, `P=2`) ตาม `avg_wait_ms` และ Throughput ต่อ Epoch โดยไม่เช็กเพดาน RAM ล่วงหน้า → ผลคือใน S3 แครช OOM ที่ `W=4, P=2` (`607.1 MB > 600 MB`)

2. **`Plumber` (Kuchnik et al., CMU/ETH — MLSys 2022 | PDF: `Plumber.pdf`)**
   - **ทำอะไร:** วิเคราะห์กราฟ Pipeline และใช้ **Linear Programming (LP)** หาจุดคอขวดพร้อมจัดสรร CPU/RAM/Cache แบบ Static ครั้งเดียว
   - **จุดอ่อนเมื่อเทียบกับเรา:** สมมติว่า **CPU ทุกคอร์แรงเท่ากัน (Homogeneous)** ไม่รู้จัก P/E-Core Affinity, ไม่จูน `prefetch_factor` ร่วมกับ `num_workers` เพื่อแลก RAM, และไม่มี Runtime Safety Guard เมื่อมีโปรเซสอื่นแย่ง RAM กลางคัน
   - **วิธีทำเป็น `B4_Plumber_Static` ใน `run_poc_benchmark.py`:** โปรบ Epoch 1 ที่ `(W=2, P=2)` แล้วคำนวณ `max_w_ram = budget // per_w_ram` ร่วมกับอัตราส่วนคอขวดแบบ Static ที่ `P=2` คงที่ (Unpinned) → ผลคือใน S1 ช้ากว่าเรา `20.7%` และใน S3 แครช OOM เพราะไม่ลด `P` ลงเป็น `1`

3. **`DPT: Dataloader Parameter Tuner` (Park et al., Korea Univ. — arXiv:2210.05244, 2022 | PDF: `DPT_2022.pdf`)**
   - **ทำอะไร:** ตรงโจทย์ PyTorch ที่สุดในยุคก่อน — จูน `(num_workers, prefetch_factor)` ด้วย **Grid Search** (ลองรันไล่คู่ค่าทีละชุดแล้วเลือกตัวที่เร็วสุด)
   - **จุดอ่อนเมื่อเทียบกับเรา:** เสียเวลาจูนนานหลายรอบ (Search Overhead สูง) และระหว่างที่ Grid Search กวาดไปลอง `(W, P)` สูงๆ บนเครื่อง RAM 16GB จะ **ทำให้เครื่องแครช OOM คาการค้นหา** (เป็นตัวเลือกเสริมที่คุ้มค่ามากหากอาจารย์อยากให้เพิ่มเป็น `B5` ในบทที่ 4 เพื่อเทียบเวลาจูนและจำนวนครั้งที่แครช OOM)

4. **`DLCache` (Wang et al., Vanderbilt — ISORC 2023 | PDF: `DLCache.pdf`)**
   - **ทำอะไร:** ระบบ Remote Cache + Adaptive Multiprocess Loader ที่ใช้สูตร **Rate-Matching** $\omega = \lceil t_{\text{fetch}} / t_{\text{req}} \rceil$ กำหนดจำนวน Worker
   - **จุดอ่อนเมื่อเทียบกับเรา:** จูนเฉพาะ `num_workers` (ไม่จูน `prefetch_factor`), ไม่คุมเพดาน Host RAM, ไม่แยก P/E-Core, และผูกกับ ZeroMQ/NFS
   - **วิธีทำเป็น `B2_DLCache_RateMatch` ใน `run_poc_benchmark.py`:** คำนวณ $\omega = \lceil t_{\text{fetch}} / t_{\text{gpu}} \rceil$ หลังจบ Epoch 1 โดยตั้ง `P=2` คงที่และ Unpinned → ใน S1 ช้ากว่าเรา `15.1%` และใน S3 แครช OOM ที่ `621.8 MB`

5. **`cedar` (Zhao et al., Stanford — PVLDB 2024 | PDF: `Cedar.pdf`)**
   - **ทำอะไร:** สร้าง Unified Pipeline DSL + Optimizer ที่ทำ Operator Fusion, Reordering, Caching และ Offloading ข้ามเครื่องได้
   - **ทำไมเทียบเชิงคุณสมบัติใน Ch. 2 เท่านั้น:** บังคับให้ผู้ใช้รื้อเขียน Data Pipeline ใหม่ตาม API ของ `cedar` ไม่ใช่ Drop-in PyTorch `DataLoader` และไม่ได้จัดการ Hybrid P/E-Core Affinity

6. **`SPDL` (Hira et al., Meta — arXiv:2504.20067, 2025/2026 | PDF: `SPDL.pdf`)**
   - **ทำอะไร:** เขียน Data Loading Library ใหม่ที่ใช้ **Async Thread Pool + Python 3.13t (Free-Threading / No-GIL)** แทน Multiprocessing เพื่อลด RAM และเพิ่มความเร็ว
   - **ทำไมเทียบเชิงคุณสมบัติใน Ch. 2 เท่านั้น:** ต้องเปลี่ยนไปใช้ API ของ SPDL (และได้ประโยชน์เต็มที่บน Python 3.13t ซึ่งหลาย Library วิทยาศาสตร์ยังไม่รองรับสมบูรณ์) รวมถึง **ไม่มี Auto-tuner** คอยคำนวณ concurrency/buffer ตามความเร็ว GPU และงบ RAM ให้ผู้ใช้

---

## ส่วนที่ 3: โพยงานวิจัย Forward Citations ปี 2025–2026 (เผื่ออาจารย์ถามถึงงานล่าสุด)

| กลุ่มทิศทางปี 2025–2026            | เปเปอร์ตัวแทน                              | ใจความสำคัญ (1 บรรทัด)                                                                         | สถานะไฟล์ PDF                                                                         |
| ---------------------------------- | ------------------------------------------ | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| **1. สำรวจ/ยืนยันว่าปัญหายังอยู่** | `Anatomy of a Data Pipeline` (พ.ย. '26)    | ศึกษา PyTorch 11 โมเดล (CV/NLP/Medical/Speech) ยืนยันว่าคอขวดการตั้งค่า Data Pipeline ยังไม่จบ | ✅ โหลดแล้ว: `Anatomy_Data_Pipeline_2026.pdf`                                         |
|                                    | `Data-Loader Landscape` (IEEE BigData '24) | เปรียบเทียบสถาปัตยกรรม DataLoader หลากหลายค่าย ชี้ให้เห็น Trade-off ระหว่างความเร็วกับ RAM     | ✅ โหลดแล้ว: `DataLoader_Landscape_2024.pdf`                                          |
|                                    | `CoDL` (ACM HPDC '26)                      | พิสูจน์ว่า Data Stalls กินเวลา **50–85%** และ DataLoader Workers แย่ง CPU ของ GPU-launch thread จน **CUDA API ช้าลง 3.3× / Compute ช้าลง +127.4%** (ระบุชัดว่าเป็น *Diagnosis, not mitigation*) | ✅ ตรวจเนื้อหาเต็มแล้ว: `CoDL.pdf` |
| **2. Autotune/Predict คนละวิธี**   | `SysPilot` (พ.ย. '26)                      | จูนลดการแย่งทรัพยากรข้าม Library แต่ต้องเขียน _Library Performance Contracts_ ล่วงหน้า         | ✅ โหลดแล้ว: `SysPilot_2026.pdf`                                                      |
|                                    | `AIRE` (IEEE ICE/ITMC '26)                 | ใช้ Random Forest **เทรนแบบ Offline** ทำนาย CPU/RAM ของ Offline Tabular Preprocessing (CPU ข้าม Dataset ได้ $R^2=0.852$ แต่ **ทำนาย RAM ข้าม Dataset พัง $R^2=0.145$ / ติดลบใน LODO** เพราะไวต่อ Scale!) | ✅ ตรวจเนื้อหาเต็มแล้ว: `AIRE_AI-Based_Resource_Estimation_for_Data_Preprocessing_Pipelines.pdf` |
| **3. Cluster / Multi-Job Scale**   | `Seneca` (พ.ย. '25)                        | แบ่งพาร์ติชัน Cache (encoded/decoded/augmented) สำหรับ **หลายจ็อบพร้อมกัน**                    | ✅ โหลดแล้ว: `Seneca_2025.pdf`                                                        |
|                                    | `DataHelix` (พ.ย. '26)                     | CPU-GPU Co-Scheduling Data Plane สำหรับ Multimodal บน **Distributed Multi-GPU Cluster**        | ✅ โหลดแล้ว: `DataHelix_2026.pdf`                                                     |
|                                    | `TensorSocket` (ACM SIGMOD '25)            | แชร์ DataLoader ข้าม **หลาย Training Jobs ที่รันพร้อมกัน** (HPO/NAS) ลด CPU/Cloud cost 50% (ไม่ได้จูน `num_workers`/`prefetch_factor` ของ Single Job) | ✅ ตรวจเนื้อหาเต็มแล้ว: `TensorSocket.pdf` |

> [!TIP] ข้อค้นพบสำคัญจากการตรวจเนื้อหาเต็มของ 3 PDF ล่าสุด (`CoDL`, `AIRE`, `TensorSocket`) — ใช้ตอบอาจารย์ได้ทันที:
> 1. **`CoDL` (ACM HPDC '26) ยืนยันปรากฏการณ์ใน S1 ของเราแบบตรงตัว:** CoDL พบว่าแม้ DataLoader จะไม่แตะ GPU Kernel แต่การที่ Worker แย่ง CPU ไป Preempt ตัว GPU-launch thread ทำให้ CUDA API ช้าลง `3.3×` และเวลา Compute พุ่ง `+127.4%` — นี่คือเหตุผลทางวิทยาศาสตร์ว่าทำไมใน S1 ตัว `SmartDataLoader` ที่ล็อก `1 Worker/P-Core + OMP_NUM_THREADS=1` จึงลด `Avg GPU Step` ลงได้และเร็วกว่า `B2/B3/B4` ถึง `+15%–21%`! แถมผู้แต่ง CoDL เองระบุไว้ใน Limitations ข้อ 4 ว่า **"Diagnosis, not mitigation"** ซึ่งงานเรานี่แหละคือฝั่ง Mitigation บน Single-Node
> 2. **`AIRE` (IEEE ICE/ITMC '26) ยืนยันว่าทำไมการวัด RAM หน้างาน (`smaps_rollup`) ดีกว่า Offline ML:** AIRE เทรน Random Forest บน 27 ชุดข้อมูลแล้วพบเองว่าเวลาเจอ Dataset ใหม่ที่ Scale ต่างออกไป การทำนาย RAM พังทันที (`Global R² = 0.145`, LODO ติดลบ) ในขณะที่สมการจาก Warmup `smaps_rollup` ของเราไม่ต้องเทรน Offline และทำนาย RAM ของ 3D KiTS19 คลาดเคลื่อนแค่ `~1.3%`
> 3. **`TensorSocket` (ACM SIGMOD '25) แก้คนละโจทย์อย่างชัดเจน:** ออกแบบมาแชร์ Batch ข้ามหลายโมเดลที่รันพร้อมกัน (Multi-Job Collocation) ไม่มีแม้แต่คำว่า `num_workers` ในทั้งเปเปอร์ จึงเป็นงานที่ Complementary (เสริมกันได้) ไม่ใช่คู่เทียบตรงกับ Single-Job Auto-Configuration
