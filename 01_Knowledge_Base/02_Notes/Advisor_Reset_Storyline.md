---
tags:
  - advisor-meeting
  - research-journey
  - storyline
  - auto-tuning
  - smart-dataloader
aliases:
  - Advisor Reset Storyline
  - Research Journey Full Script
date: 2026-12-07
---

# 🧭 เส้นทางงานวิจัยตั้งแต่จุดเริ่มต้นสู่ข้อเสนอวิทยานิพนธ์ฉบับสมบูรณ์ (Research Journey & MVT Proposal)

> **Parent MOC:** [[00_Master_Dashboard]] | **Decision Blueprint:** [[01_Knowledge_Base/02_Notes/MVT_Thesis_Decision_and_Roadmap|MVT_Thesis_Decision_and_Roadmap]] | **Diary:** [[02_Research_Diary]] | **PoC Experiment:** [[02_Experiments/4_smart_dataloader_poc/experiment_summary|Exp 4 SmartDataLoader PoC]]
> **วัตถุประสงค์เอกสาร:** ใช้สำหรับเล่าให้อาจารย์ที่ปรึกษาฟังตั้งแต่จุดเริ่มต้น (Reset & Align) เพื่อให้เห็นภาพรวมที่ชัดเจน ไม่สับสน และขอเคาะล็อกขอบเขตวิทยานิพนธ์ (Minimum Viable Thesis) พร้อมผล Proof-of-Concept จริง

---

## 🎤 บทพูดเปิดประเด็น (30 วินาทีแรก)

> *"อาจารย์ครับ เนื่องจากเราเว้นช่วงไปนานและรอบก่อนผมพาไปลงลึกเรื่องแก้โค้ดของ MinatoLoader จนอาจดูหลุดจากโจทย์ตั้งต้น วันนี้ผมจึงขอสรุปเส้นทางงานวิจัยตั้งแต่จุดเริ่มต้น 5 ขั้นสั้นๆ ให้เห็นว่าทำไมตอนนั้นถึงแวะไปดู Minato เราได้บทเรียนอะไรกลับมา และวันนี้ผมได้ปรับโฟกัสกลับมาที่โจทย์หลักเรื่อง **Auto-Configuration ของ PyTorch DataLoader แบบ Single-Node ภายใต้เพดาน RAM จำกัด (ครอบคลุมทั้ง Workstation/Laptop และ Single-GPU Server/Container)** โดยตัด Minato ออกจาก Baseline หลัก เทียบกับงานวิจัยสาย Auto-tuning โดยตรง 5 แนวทาง และรันผล Proof-of-Concept บนข้อมูลจริงครบแล้วครับ"*

---

## 📖 ส่วนที่ 1: เล่าเส้นทางวิจัยตั้งแต่ต้น (The 5-Act Research Journey)

```mermaid
flowchart LR
    A["1. จุดเริ่มต้นจริง<br/>เคสพยากรณ์ Cold-Start ช้า<br/>(ลืมตั้ง num_workers)"] --> B["2. คำถามวิจัยตั้งต้น<br/>ทำระบบ Auto-Tune<br/>(num_workers, prefetch)<br/>ไม่ให้ GPU รอ & ไม่ให้ RAM เต็ม"]
    B --> C["3. จุดที่แวะออกนอกทาง<br/>ไปเจอ MinatoLoader ('26)<br/>พบว่าโค้ดไม่ครบ & แก้คนละโจทย์<br/>(แก้ขนาดไฟล์เบ้ ไม่ใช่จูนพารามิเตอร์)"]
    C --> D["4. บทเรียนล้ำค่าที่ได้กลับมา<br/>(1) จูนกลาง Epoch ใน Python ช้า<br/>(2) เกินจำนวน P-Core แล้วติดคอขวด E-Core"]
    D --> E["5. ตกผลึกหัวข้อ MVT ปัจจุบัน<br/>SmartDataLoader: Proactive<br/>Memory- & Topology-Aware<br/>Auto-Configuration"]
```

### ฉากที่ 1: จุดกำเนิดจากปัญหาของผู้ใช้จริง (The Real-World Pain Point)
- เริ่มจากกรณีศึกษาของรุ่นน้องที่เทรนโมเดล **พยากรณ์ข้อมูลขนาดใหญ่ (Forecasting / Large Tensor Data)** แล้วเจอปัญหา **Cold-start โหลดข้อมูลช้ามากจน GPU ว่างงาน**
- เมื่อเข้าไปตรวจสอบพบว่าสาเหตุหลักคือใช้ค่าเริ่มต้นของ PyTorch (`num_workers=0`) เพราะผู้ใช้ทั่วไป **ไม่รู้ว่าจะตั้ง `num_workers` และ `prefetch_factor` เท่าไหร่** — ตั้งน้อยไป GPU ก็รอ (Data Starvation) แต่พอตั้งมากไปตามจำนวนคอร์ซีพียู เครื่องที่มี RAM จำกัด (16–32 GB) ก็เกิด **Out-of-Memory (OOM) หรือ Swap Thrashing** จนเครื่องค้าง
- ในการทดลองระยะแรกของเรา ([[02_Experiments/2_experiment_scaling/experiment_summary|Experiment 2: Worker & Model Scaling]]) เราพิสูจน์บนเครื่องจริงแล้วว่า **ค่าที่เหมาะสมไม่ได้ตายตัว**: โมเดลเบาอย่าง `MobileNetV3` ต้องการ Worker หลายตัวช่วยป้อนข้อมูล แต่พอสลับเป็นโมเดลหนักอย่าง `ResNet` แค่ `W=1–2` ก็อิ่มตัว GPU 98% แล้ว การเปิด Worker เกินจึงเป็นการผลาญ RAM โดยเปล่าประโยชน์

### ฉากที่ 2: การสำรวจงานวิจัยสาย Auto-Tuning และเหตุผลที่เคยแวะไปดู MinatoLoader
- เราตั้งเป้าสร้างระบบ **Auto-Tune พารามิเตอร์ DataLoader** ให้ผู้ใช้ไม่ต้องเดาค่าเอง จึงทบทวนวรรณกรรมกว่า 27 ฉบับ (เช่น `tf.data AUTOTUNE`, `Plumber`, `DLCache`, `DPT`, `Cedar`, `SPDL`)
- ระหว่างค้นเปเปอร์ใหม่ล่าสุดของปี 2026 เราไปเจอ `MinatoLoader (EuroSys '26)` ซึ่งเคลมว่ามี Adaptive Worker Scheduler เราจึงดึงโค้ดมาทดสอบเชิงลึก (Experiment 3.1–3.5)

### ฉากที่ 3: ข้อสรุปจากการชำแหละ MinatoLoader (สอดคล้องกับคำแนะนำอาจารย์รอบล่าสุด)
จากการทดลองจริงและคำชี้แนะของอาจารย์เมื่อวันที่ 7 ธ.ค. เราสรุปชัดเจนว่า **ไม่ควรยึด MinatoLoader เป็นฐานหรือคู่เทียบหลัก** เพราะ:
1. **แก้คนละโจทย์ (Problem Mismatch):** MinatoLoader มุ่งแก้ปัญหา *ข้อมูลแต่ละชิ้นใช้เวลาแปลงไม่เท่ากัน (Per-sample Variability)* ด้วยการแยกคิว Fast/Slow (ซึ่งปัจจุบัน PyTorch 2.6+ ก็มีพารามิเตอร์ `in_order=False` มาช่วยแก้ในตัวแล้ว) ไม่ได้แก้โจทย์การตั้งค่า `(num_workers, prefetch_factor)` ภายใต้งบ RAM ของเครื่องทั่วไป
2. **ความน่าเชื่อถือของ Artifact:** โค้ดบน GitHub ของผู้แต่งไม่ตรงกับที่เคลมในเปเปอร์หลายจุด (ฮาร์ดโค้ด Timeout, ไม่มีโค้ด Worker Scheduler) และเพิ่งมี Citation เพียง 1 รายการ

### ฉากที่ 4: สิ่งที่ไม่สูญเปล่า — 2 ข้อค้นพบทางวิศวกรรมที่ได้จากการทดลองที่ผ่านมา
แม้จะตัด MinatoLoader ออก แต่การทดลองใน Experiment 3.3 และ 3.4 บนเครื่องจริง (`Intel i5-12450HX: 4 P-Cores + 4 E-Cores, RAM 16GB`) มอบ **หลักฐานเชิงประจักษ์ 2 ข้อ** ที่เป็นรากฐานสำคัญของระบบใหม่ของเรา:
1. **Mid-Epoch Python Respawn Penalty (จาก Exp 3.3):** ใน PyTorch ซึ่งใช้ `multiprocessing` (คนละสถาปัตยกรรมกับ C++ Thread Pool ของ `tf.data`) การสั่งสร้าง/ทำลาย Worker กลางอากาศระหว่าง Epoch มี Overhead สูงจนความเร็วเฉลี่ยแพ้การตั้งค่าคงที่ $\implies$ **ดังนั้น การจูนใน PyTorch ต้องใช้ Warmup Micro-Profiling ครั้งเดียวแล้วปรับที่รอยต่อ Epoch (Epoch-Boundary)**
2. **Hybrid CPU E-Core Straggler Effect (จาก Exp 3.4):** ซีพียูยุคใหม่ (Intel Gen 12+ และ Apple M-series) เป็นแบบ **Hybrid (P-Cores เร็ว + E-Cores ช้า)** เนื่องจาก PyTorch DataLoader จ่ายงานให้ Worker แบบ **Round-Robin Ring** การเพิ่ม Worker ล้นจาก P-Cores ไปยัง E-Cores ทำให้ทั้งวงถูกรั้งด้วยความเร็วของ E-Core (Straggler) และแย่ง Lock กันจนช้าลง! $\implies$ **กฎยอดฮิตอย่าง `num_workers = os.cpu_count()` จึงใช้ไม่ได้ผลและเป็นโทษบนเครื่องยุคใหม่!**

---

## 📚 ส่วนที่ 2: งานวิจัยสาย Auto-Tuning โดยตรง (2021–2026) และช่องว่างวิจัย (Research Gap)

เราคัดเฉพาะ **6 ระบบหลักที่ใกล้โจทย์ Single-Node Auto-Tuning / Data Loading ที่สุด** มาเทียบเชิงคุณสมบัติในตารางหลัก (ทุกฉบับมี PDF เก็บไว้พร้อมอ้างอิงใน `01_Knowledge_Base/01_Papers/` และตัด MinatoLoader ออกจากการเทียบหลักเพราะแก้คนละโจทย์):

| งานวิจัย / ระบบ (ปี) | PyTorch Drop-in | Joint `(W, P)` | Proactive RAM Budget (0 OOM) | Hybrid P/E-Core | Runtime Guard | จุดอ่อนหลัก และบทบาทในวิทยานิพนธ์ |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **1. `tf.data AUTOTUNE`**<br>*(Google — [PVLDB '21](https://www.vldb.org/pvldb/vol14/p2145-murray.pdf), 169 cites)* | ✗ *(TF C++)* | ✓ *(Threads + Buf)* | ✗ *(Reactive)* | ✗ | ✗ | Gradient Descent บนคิว M/M/1/k; ไม่คุมเพดาน Host RAM ล่วงหน้า **→ Baseline `B3` (Reactive Step-Tuner)** |
| **2. `Plumber`**<br>*(CMU/ETH — [MLSys '22](https://arxiv.org/abs/2111.04131), 41 cites)* | ✗ *(TF/Annot.)* | ✗ *(W / Cache)* | △ *(Static LP)* | ✗ | ✗ | Linear Programming สมมติทุกคอร์แรงเท่ากัน ไม่มี Runtime Guard **→ Baseline `B4` (Static LP Model)** |
| **3. `DPT`**<br>*(Korea Univ. — [arXiv:2210.05244](https://arxiv.org/abs/2210.05244), '22)* | ✓ | ✓ *(Grid Search)* | ✗ *(แครชตอนกวาด)* | ✗ | ✗ | กวาด Grid Search หลายรอบช้าและเสี่ยงแครช OOM บนเครื่อง 16GB **→ Ch. 2 (+ ตัวเลือกเสริมเทียบ Search Overhead ใน Ch. 4)** |
| **4. `DLCache`**<br>*(Vanderbilt — [ISORC '23](https://www.dre.vanderbilt.edu/~gokhale/WWW/papers/ISORC23_DLCache.pdf), 4 cites)* | △ *(ZeroMQ/NFS)* | ✗ *(เฉพาะ W)* | ✗ | ✗ | ✗ | Rate-Matching $\omega=\lceil t_{\text{fetch}}/t_{\text{req}}\rceil$ ไม่จูน `P` ไม่ดู RAM **→ Baseline `B2` (Rate-Matching)** |
| **5. `cedar`**<br>*(Stanford — [PVLDB '24](https://arxiv.org/abs/2401.08895), 23 cites)* | ✗ *(DSL ใหม่)* | △ *(Graph Opt)* | △ *(Offload)* | ✗ | ✗ | ต้องเขียน Pipeline ใหม่ด้วย API ของ `cedar` ไม่ใช่ Drop-in **→ เทียบเชิงคุณสมบัติใน Ch. 2** |
| **6. `SPDL`**<br>*(Meta — [arXiv:2504.20067](https://arxiv.org/abs/2504.20067), '25–'26)* | ✗ *(API ใหม่)* | ✗ *(Manual)* | △ *(ลด RAM ด้วย Thread)* | ✗ | ✗ | ใช้ Thread-pool/Python 3.13t แทน Multiprocessing แต่ไม่มี Auto-tuner **→ เทียบเชิงคุณสมบัติใน Ch. 2** |
| **★ `SmartDataLoader` (Ours)** | **✓ (1 บรรทัด)** | **✓ `(W*, P*)`** | **✓ (`smaps_rollup`)** | **✓ (P-Core / Phys Pin)** | **✓ (Epoch Re-Solve)** | **1-Core First-Principles · 0 Magic Numbers · 0 OOM (Single-Node, Hybrid & Server)** |

### 🔎 สรุปภาพรวม Forward Citations ปี 2025–2026 (เช็กจาก OpenAlex ถึง พ.ย. 2026)
งานวิจัยรุ่นใหม่ที่อ้างอิงต่อจาก 6 ระบบข้างบนแตกออกเป็น 3 กลุ่ม ซึ่ง **ยังไม่มีงานใดแก้โจทย์ Drop-in Commodity Auto-Configuration ของเรา** *(อ่านรายละเอียดทีละเปเปอร์ได้ที่ [[01_Knowledge_Base/02_Notes/Core_Baselines_and_2026_Deep_Dive|Core_Baselines_and_2026_Deep_Dive]])*:
1. **งานสำรวจที่ยืนยันว่าปัญหาเรายังไม่ถูกแก้ (อ้างในบทที่ 1):** `Anatomy of a Data Pipeline` ([arXiv:2611.37532](https://doi.org/10.48550/arxiv.2611.37532), พ.ย. '26) และ `CoDL` ([ACM HPDC '26](https://doi.org/10.1145/3806645.3816128)) ยืนยันว่า Data Stalls กินเวลาเทรน **50–85%** โดย CoDL พิสูจน์ว่า DataLoader Workers แย่ง CPU ของ GPU-launch thread จน CUDA API ช้าลง `3.3×` (และระบุชัดว่าเป็น *Diagnosis, not mitigation*)
2. **งาน Autotuning / Prediction คนละข้อจำกัด:** `SysPilot` ([arXiv:2611.06078](https://doi.org/10.48550/arxiv.2611.06078), พ.ย. '26 — ต้องเขียน *Library Performance Contracts*) และ `AIRE` ([IEEE ICE/ITMC '26](https://doi.org/10.1109/ice/itmc69012.2026.11814881) — เทรน Random Forest แบบ Offline สำหรับ Tabular และพบเองว่าทำนาย RAM ข้าม Dataset พัง `R²=0.145`)
3. **งานสเกล Cluster / Multi-Job (คนละโจทย์กับ Single-Node Commodity):** `TensorSocket` ([ACM SIGMOD '25](https://doi.org/10.1145/3749185)) / `Seneca` ([arXiv:2511.13724](https://doi.org/10.48550/arxiv.2511.13724)) เน้นแชร์ DataLoader/Cache ข้ามหลายจ็อบพร้อมกัน (HPO/NAS) ส่วน `DataHelix` ([arXiv:2611.09411](https://doi.org/10.48550/arxiv.2611.09411), พ.ย. '26) และ `MegaScale-Data` ([ACM '26](https://doi.org/10.1145/3767295.3803568)) เป็น Distributed Data Plane บนคลัสเตอร์ใหญ่

### 🎯 สรุป Research Gap ที่คมและชัดเจนที่สุดของวิทยานิพนธ์นี้
> **ยังไม่มีระบบ Auto-Configuration แบบ Python Drop-in สำหรับ PyTorch DataLoader ในงาน Single-Node ภายใต้เพดาน RAM จำกัด ที่ใช้โลจิคแกนหลักแบบ First-Principles เพียงชุดเดียวในการ (1) แยกวัดหน่วยความจำจริงระดับโพรเซส (`USS` vs `Pss_Shmem`) จาก `/proc/<pid>/smaps_rollup` เพื่อจูนคู่ `(num_workers, prefetch_factor)` ร่วมกันในรอบเดียวโดยไร้ Magic Numbers และไม่ต้องทำ Grid Search, (2) ตรวจโครงสร้างซีพียูอัตโนมัติ (จำกัดคอร์ P-Core บน Hybrid CPU และ fallback เป็น Physical Cores บน Homogeneous Server) พร้อมผูก Core Affinity + `OMP_NUM_THREADS=1`, และ (3) เรียกซ้ำสมการแกนหลักที่รอยต่อ Epoch หาก RAM จริงจาก OS หดลงกลางคัน**

---

## ⚙️ ส่วนที่ 3: สถาปัตยกรรมและสมการของ `SmartDataLoader` (Proposed Method)

ผู้ใช้เปลี่ยนโค้ดเพียงบรรทัดเดียวจาก `DataLoader(...)` เป็น `SmartDataLoader(...)` โดยระบบทำงานอัตโนมัติใน 4 ขั้นตอน:

1. **Hybrid CPU Topology & RAM Inspector (`< 5 ms` ก่อนเริ่ม Epoch 1):**
   - อ่าน `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` และ `topology/core_id` แยกคอร์จริงเป็นกลุ่ม **P-Cores ($C_P$)** และ **E-Cores ($C_E$)** อัตโนมัติ (เช่น บนเครื่องทดสอบตรวจพบ `4 P-Cores @ 4400 MHz` + `4 E-Cores @ 3100 MHz`)
   - กำหนดงบหน่วยความจำปลอดภัย $M_{\text{budget}} = \gamma \cdot M_{\text{avail}}$
2. **Zero-Hook Warmup Micro-Profiler (รันแค่ 10 Batches แรกของ Epoch 1 ที่ค่าปลอดภัยต่ำสุด $W_0=1, P_0=1$ บน P-Core):**
   - วัดเวลาเตรียมข้อมูลต่อ Batch ของ 1 Worker ($t_{\text{fetch}}$) และเวลา GPU ต่อ Batch ($t_{\text{gpu}}$)
   - อ่าน `/proc/<pid>/smaps_rollup` แยก **Unique Set Size ของ Worker (`m_uss`)** ออกจาก **IPC Shared Memory (`Pss_Shmem`)** และวัดขนาด Tensor จริงต่อ Batch (`m_batch`) — ได้สมการ Producer-Consumer Queue แบบ **First-Principles ไร้ Magic Numbers** ($P$ queued + $1$ in-flight batch ต่อ Worker):
     $$\widehat{M}(W, P) = M_{\text{shm,0}} + W \cdot m_{\text{uss}} + W \cdot (P + 1) \cdot m_{\text{batch}} \le (1 - \epsilon) M_{\text{budget}}$$
     โดย $M_{\text{shm,0}} = \max(0, \text{Pss\_Shmem}_0 - 2 m_{\text{batch}})$ คือฐาน IPC ของ CUDA/Runtime และ $\epsilon = 0.10$ คือ Safety Headroom
3. **1-Core Closed-Form Solver บน Fast Physical Cores ($W \in \{1..C_{\text{fast}}\}, P \in \{1, 2\}$):**
   - จำกัด Worker Pool เฉพาะ Fast Physical Cores $C_{\text{fast}}$ ($= C_P$ บน Hybrid CPU เพื่อตัด Round-Robin E-Core Straggler และแยก OS noise ออกไปที่ E-Cores; $= C_{\text{phys}}$ บน Homogeneous Server) พร้อมผูก `1 Worker/Core` + `OMP_NUM_THREADS=1`
   - คำนวณความต้องการขนานตรงตัว $W_{\text{req}} = \lceil t_{\text{fetch}} / t_{\text{gpu}} \rceil$:
     - **กรณี Compute-Bound ($\exists W \ge W_{\text{req}}$ ใต้งบ RAM):** เลือก $W^*$ **น้อยที่สุด** (ประหยัด RAM สูงสุดโดย GPU อิ่มตัว), Tie-break ด้วย $P^*$ สูงกว่า
     - **กรณี Data-Bound / RAM ตึง:** เลือก $W^*$ **มากที่สุด** ที่เข้าใต้งบ, Tie-break ด้วย $P^*$ สูงกว่า (ระบบลด $P: 2 \to 1$ อัตโนมัติเพื่อคง $W^*$ ไว้โดยไม่ OOM)
4. **Epoch-Boundary Re-Solve (เรียกใช้สมการแกนหลักตัวเดิม):**
   - เปลี่ยนค่าเฉพาะตอนขึ้น Epoch ใหม่ (ไร้ Mid-epoch respawn overhead) และถอด Proxy ออก 100% ตั้งแต่ Epoch 2+
   - หากที่รอยต่อ Epoch พบว่า RAM จริงเกินงบ (หรือ `psutil.virtual_memory().available` หดลงจากโปรเซสอื่น) ระบบจะเรียกสมการแกนหลักตัวเดิมคำนวณ `(W*, P*)` ใหม่ทันทีใน 1 รอบ

---

## 📊 ส่วนที่ 4: ผลการทดลอง Proof-of-Concept จริงบนเครื่อง (รันเสร็จสมบูรณ์แล้ว)

> **รายละเอียดโค้ดและกราฟฉบับเต็ม:** [[02_Experiments/4_smart_dataloader_poc/experiment_summary|Exp 4: SmartDataLoader PoC]] (`Intel i5-12450HX 4P+4E`, `16GB RAM`, `RTX 3050 6GB`, Subprocess Isolation 100%)

### สรุปผลเปรียบเทียบ `SmartDataLoader` (1-Core First-Principles) กับ 5 Baselines (`3 Interleaved Repeats, mean ± std`)

| สถานการณ์ทดสอบ | `B0: Default` `(W=0)` | `B1: Naive` `(CPU=12, P=2)` | `B2: DLCache` `(Rate, P=2)` | `B3: tf.data` `(Reactive, P=2)` | `B4: Plumber` *(Fair W=1 Probe, P=2)* | **`Ours: SmartDataLoader`** | ข้อสรุปชี้ขาด (Key Takeaway) |
|---|---|---|---|---|---|---|---|
| **S1: 2D Data-Bound**<br>`Imagenette2-320 · MobileNetV3`<br>*(งบ RAM 1,400 MB)* | `144.9 ± 3.7 img/s`<br>(76 MB) | **✖ OOM (3/3)**<br>(1,647 MB) | `418.1 ± 16.8 img/s`<br>`(W=6,P=2)`<br>(1,119 MB) | `405.3 ± 14.8 img/s`<br>`(W=6,P=2)`<br>(1,030 MB) | **✖ OOM (2/3)**<br>`(W=8,P=2)`<br>(1,434 MB) | **`416.3 ± 9.3 img/s`**<br>**`(W*=4,P*=2)`**<br>**(787 ± 21 MB, 0/3 OOM)** | **ความเร็วเทียบเท่าจุดสูงสุด (`B2`) แต่นิ่งกว่าและประหยัด RAM 24–30%** โดย `0/3 OOM` (ขณะ `B1, B4` แครช) |
| **S2: 2D Compute-Bound**<br>`Imagenette2-320 · ResNet-50`<br>*(งบ RAM 1,400 MB)* | `72.4 ± 0.3 img/s`<br>(28 MB) | `70.2 ± 0.1 img/s`<br>**(782 MB)** | `82.5 ± 0.2 img/s`<br>`(W=2,P=2)`<br>(169 MB) | `81.6 ± 0.1 img/s`<br>`(W=1,P=2)`<br>(103 MB) | `79.4 ± 0.2 img/s`<br>`(W=2,P=2)`<br>(172 MB) | **`81.2 ± 0.2 img/s`**<br>**`(W*=1,P*=2)`**<br>**(115 ± 7 MB, GPU 98.7%)** | **ลดเหลือ `W*=1` ครบ 3/3 รอบ ประหยัด RAM 85.3% (`6.8×`) เทียบ `B1` และ 33% เทียบ `B4`** |
| **S3: 3D Medical High-RAM**<br>`KiTS19 3-Window 3D-UNet`<br>*(งบ RAM ตึง 600 MB)* | `11.00 ± 0.69 v/s`<br>(108 MB) | **✖ OOM (3/3)**<br>(2,215 MB) | **✖ OOM (3/3)**<br>`(W=2,P=2)`<br>(764 MB) | **✖ OOM (3/3)**<br>`(W=4,P=2)`<br>(1,099 MB) | `13.60 ± 0.41 v/s`<br>`(W=1,P=2)`<br>**⚠ OOM 1/3** (311 MB) | **`22.38 ± 0.20 v/s`**<br>**`(W*=2,P*=1)`**<br>**(508 ± 26 MB, 0/3 OOM)** | **เร็วกว่า `B4` ที่รอดแบบแฟร์ถึง `+64.6%` และเร็วกว่า `B0` `2.03×`** เพราะลด `P: 2→1` เพื่อคง `W*=2` ไว้ และรอด `0 OOM` ครบทั้ง Sweep `500–950 MB` |

### ผล Ablation ยืนยันสมมติฐานทางวิศวกรรมทั้ง 2 ข้อ
1. **Ablation A (แยก `OMP=1` vs Hybrid P-Core Pinning บน `Imagenette2-320`):** `4W Pinned P-Cores (OMP=1, Ours)` ทำได้ **`522.4 img/s` (`Wait 4.1 ms`)** ชนะ `4W Unpinned OS (OMP=1 Only)` (`469.5 img/s`, `Wait 15.2 ms`, ช้ากว่า `-10.1%` — พิสูจน์ชัดว่าผลชนะมาจาก P-Core Pinning จริงไม่ใช่แค่ `OMP=1`!), ชนะ `6W Mixed 4P+2E` (`413.9 img/s`, ช้าลง `-20.8%`, RAM `1,153 MB`), และชนะ `12W os.cpu_count()` (`314.4 img/s`, RAM `1,708 MB`)
2. **Ablation B (Dynamic Memory-Spike Re-Solve):** เมื่อจำลองโปรแกรมอื่นแย่ง RAM กลางคันจนงบลดจาก `920 → 490 MB` ที่ Epoch 4 ระบบตรวจจับและเรียกสมการแกนหลักตัวเดิมปรับลดจาก `(W=3, P=1)` (`670 MB`) ลงมาเป็น `(W=1, P=2)` ที่รอยต่อ Epoch ทันที กดการใช้ RAM เหลือ **`394–403 MB < 490 MB`** ใน Epoch 5–6 โดยไม่เกิด OOM Crash!

---

## 🛡️ ส่วนที่ 5: โพยคำถาม-คำตอบดักทางอาจารย์และกรรมการ (Advisor Q&A Cheat Sheet)

1. **คำถาม:** *"ทำไมรอบนี้ถึงตัด MinatoLoader ออก ไม่เอามาเทียบแล้ว?"*
   - **คำตอบ:** *"ตามที่อาจารย์ชี้แนะรอบก่อนเลยครับ พอผมกลับไปกางนิยามปัญหาตั้งแต่ต้น (เคสงานพยากรณ์ที่โหลดช้าเพราะตั้งค่า Worker ไม่เป็น) พบว่า MinatoLoader มันแก้คนละโจทย์ คือแก้ความเหลื่อมล้ำของเวลาแปลงไฟล์ต่อชิ้น (Per-sample Skew) ซึ่งปัจจุบัน PyTorch 2.6+ ก็มี `in_order=False` มาช่วยแล้ว แถมโค้ดต้นฉบับของเขาไม่ครบและมีแค่ 1 Citation ผมจึงย้ายมาเทียบกับ 5 แนวทางสาย Auto-tuning พารามิเตอร์โดยตรง (`Default`, `CPU Heuristic`, `DLCache Rate-Matching`, `tf.data-style Reactive`, `Plumber Static LP`) ซึ่งตรงโจทย์ 100% และมีเปเปอร์อ้างอิงชัดเจนทุกตัวครับ"*
2. **คำถาม:** *"แค่หาค่า `num_workers` กับ `prefetch_factor` ทำไมไม่รัน Grid Search เหมือนเปเปอร์ `DPT`?"*
   - **คำตอบ:** *"Grid Search ภายใต้เพดาน RAM จำกัดมีจุดตาย 2 ข้อครับ: (1) เสียเวลารันลองผิดลองถูกหลายรอบ และ (2) ตอนที่ Grid Search กวาดไปลองค่าสูงๆ เช่น `(W=8, P=4)` บนข้อมูล 3D CT เครื่องจะเกิด **OOM Crash ตายกลางอากาศ** ทันที ในขณะที่ `SmartDataLoader` ของเราวัด `USS` และ `Pss_Shmem` จริงแค่ 10 Batches แรกที่ `(W0=1, P0=1)` แล้วคำนวณจุดที่ปลอดภัยใต้เพดาน RAM ในรวดเดียว (One-shot First-Principles) โดยแครชเป็นศูนย์ครับ"*
3. **คำถาม:** *"ระบบนี้ใช้ได้แค่โน้ตบุ๊ก/เครื่องทั่วไป หรือใช้บนเครื่อง Server แรงๆ (เช่น Xeon + A100) ได้ด้วย?"*
   - **คำตอบ:** *"สถาปัตยกรรมรองรับ Single-GPU Server และ Cloud/SLURM Container อยู่แล้วครับ เพราะ `detect_cpu_topology()` ตรวจพบ CPU แบบ Homogeneous อัตโนมัติแล้วสลับไปใช้ Physical Cores ทั้งหมดพร้อม `1 Worker/Core + OMP=1` ส่วนสมการ `smaps_rollup` ยังคุมโควตา RAM ใน Container ได้เหมือนเดิมครับ แต่ในวิทยานิพนธ์นี้ขอล็อกขอบเขตไว้ที่ **Single-Node, Single-GPU** (ไม่รวม Multi-GPU DDP/NUMA หรือ Distributed Cluster) และถ้ามีเครื่อง Server/GPU ใหญ่ให้รันเพิ่มในบทที่ 4 สามารถนำโค้ดเดิมไปรันเป็น Cross-Hardware Validation ได้ทันทีครับ"*
4. **คำถาม:** *"ถ้าอย่างนั้นขอสรุปขอบเขตเพื่อเคาะจบ (Scope Lock) ของวิทยานิพนธ์เล่มนี้มีอะไรบ้าง?"*
   - **คำตอบ:** *"ขอบเขตล็อกชัดเจนเป็น **Single-Node, Single-GPU Python Drop-in Middleware สำหรับ PyTorch DataLoader ภายใต้เพดาน RAM จำกัด** ใช้โลจิคแกนหลัก 1-Core First-Principles เดียว (Warmup `W0=1, P0=1` + แยกวัด `USS` vs `Pss_Shmem` + Fast-Core Affinity + Epoch-Boundary Re-Solve) ทดสอบกับ 5 Baselines บนข้อมูลจริง `Imagenette2-320` (Data-Bound & Compute-Bound) และ `KiTS19` 3D Medical Segmentation ครับ"*
