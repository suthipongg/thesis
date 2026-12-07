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

> *"อาจารย์ครับ เนื่องจากเราเว้นช่วงไปนานและรอบก่อนผมพาไปลงลึกเรื่องแก้โค้ดของ MinatoLoader จนอาจดูหลุดจากโจทย์ตั้งต้น วันนี้ผมจึงขอสรุปเส้นทางงานวิจัยตั้งแต่จุดเริ่มต้น 5 ขั้นสั้นๆ ให้เห็นว่าทำไมตอนนั้นถึงแวะไปดู Minato เราได้บทเรียนอะไรกลับมา และวันนี้ผมได้ปรับโฟกัสกลับมาที่โจทย์หลักเรื่อง **Auto-Configuration ของ PyTorch DataLoader บนเครื่องทั่วไป** โดยตัด Minato ออกจาก Baseline หลัก เทียบกับงานวิจัยสาย Auto-tuning โดยตรง 5 แนวทาง และรันผล Proof-of-Concept บนเครื่องจริงมาให้ดูครบแล้วครับ"*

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

เราคัดเฉพาะงานวิจัยชั้นนำที่แก้โจทย์ **การปรับตั้งค่าพารามิเตอร์ / ทรัพยากรของ Data Pipeline** โดยตรง (ตัดงานคนละโจทย์อย่าง MinatoLoader ออกจากการเทียบหลัก):

| งานวิจัย / ระบบ (ปี) | กลไกการจูนหลัก | จุดอ่อนเมื่อนำมาใช้กับ PyTorch บน Commodity Hardware (16–32GB RAM, Hybrid CPU) |
|---|---|---|
| **1. `tf.data AUTOTUNE`**<br>*(Murray et al., Google — [PVLDB 2021](https://www.vldb.org/pvldb/vol14/p2145-murray.pdf))* | Gradient Descent บนแบบจำลองคิว M/M/1/k ปรับ C++ Threads & Buffer แบบ Reactive | ผูกติดกับ C++ Graph ของ TensorFlow; ปรับตาม Latency ย้อนหลังโดย **ไม่พยากรณ์เพดาน Host RAM ล่วงหน้า** จึงเสี่ยงเกิด OOM เมื่อข้อมูลก้อนใหญ่ |
| **2. `Plumber`**<br>*(Kuchnik et al., CMU/ETH — [MLSys 2022](https://arxiv.org/abs/2111.04131))* | ใช้ Linear Programming (LP) วิเคราะห์คอขวดและจัดสรร CPU/RAM แบบ Static | สมมติว่า **ทุกคอร์ของ CPU แรงเท่ากัน (Homogeneous Cores)** ไม่รู้จัก P-Core/E-Core Affinity และเป็นการจูน Static ที่ไม่มี Runtime Safety Rollback เมื่อเครื่องมีโปรเซสอื่นแย่ง RAM |
| **3. `DPT (Dataloader Parameter Tuner)`**<br>*(Park et al., Korea Univ. — [arXiv:2210.05244](https://arxiv.org/abs/2210.05244))* | ค้นหาคู่ `(num_workers, prefetch_factor)` ของ PyTorch ด้วย **Grid Search** | **เสียเวลาค้นหามหาศาล** (ต้องรันทดลองหลายคู่ค่า) และระหว่างกวาด Grid Search ไปเจอค่า `(W, P)` สูงๆ จะ **ทำเครื่อง RAM 16GB แครช OOM คาการค้นหา!** |
| **4. `DLCache (Adaptive Worker Loader)`**<br>*(Wang et al., Vanderbilt — [ISORC 2023](https://www.dre.vanderbilt.edu/~gokhale/WWW/papers/ISORC23_DLCache.pdf))* | คำนวณจำนวน Worker จากอัตราส่วน Rate-Matching $\omega = \lceil t_{\text{fetch}} / t_{\text{req}} \rceil$ | จูนเฉพาะ `num_workers` (**ไม่ได้จูนร่วมกับ `prefetch_factor`**), ไม่แยกแยะ P-Core/E-Core, และออกแบบผูกกับ ZeroMQ/NFS Remote Cache |
| **5. `Cedar` & `SPDL`**<br>*(Stanford [PVLDB 2024](https://arxiv.org/abs/2401.08895); Meta [arXiv:2504.20067](https://arxiv.org/abs/2504.20067), 2025)* | `Cedar` จัดกราฟ Offloading; `SPDL` เปลี่ยนไปใช้ Python 3.13t Free-Threading ลด RAM | **ไม่ใช่ Drop-in กับ PyTorch DataLoader เดิม** (บังคับผู้ใช้รื้อเขียน Pipeline ใหม่ตาม API เฉพาะ หรือต้องย้ายไปรัน Python 3.13t experimental และไม่มี Auto-tuner ปรับค่าตามความเร็ว GPU) |

### 🎯 สรุป Research Gap ที่คมและชัดเจนที่สุดของวิทยานิพนธ์นี้
> **ยังไม่มีระบบ Auto-Configuration แบบ Python Drop-in สำหรับ PyTorch DataLoader ที่สามารถ (1) ประเมินการใช้หน่วยความจำจริงระดับโพรเซส (`USS + IPC Shared Memory`) เพื่อจูนคู่ `(num_workers, prefetch_factor)` ร่วมกันภายใต้เพดาน RAM อย่างปลอดภัยในรอบเดียวโดยไม่ต้องทำ Grid Search, (2) รู้จักโครงสร้างซีพียูแบบ Hybrid (P-Core vs E-Core) พร้อมผูก Core Affinity อัตโนมัติเพื่อหลีกเลี่ยงคอขวด Round-Robin Straggler, และ (3) มีกลไก Epoch-Boundary Safety Rollback รับมือภาวะ RAM ตึงหรือความเร็วถดถอยบนคอมพิวเตอร์ทั่วไป**

---

## ⚙️ ส่วนที่ 3: สถาปัตยกรรมและสมการของ `SmartDataLoader` (Proposed Method)

ผู้ใช้เปลี่ยนโค้ดเพียงบรรทัดเดียวจาก `DataLoader(...)` เป็น `SmartDataLoader(...)` โดยระบบทำงานอัตโนมัติใน 4 ขั้นตอน:

1. **Hybrid CPU Topology & RAM Inspector (`< 5 ms` ก่อนเริ่ม Epoch 1):**
   - อ่าน `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` และ `topology/core_id` แยกคอร์จริงเป็นกลุ่ม **P-Cores ($C_P$)** และ **E-Cores ($C_E$)** อัตโนมัติ (เช่น บนเครื่องทดสอบตรวจพบ `4 P-Cores @ 4400 MHz` + `4 E-Cores @ 3100 MHz`)
   - กำหนดงบหน่วยความจำปลอดภัย $M_{\text{budget}} = \gamma \cdot M_{\text{avail}}$
2. **Zero-Hook Warmup Micro-Profiler (รันแค่ 10–20 Batches แรกของ Epoch 1 ที่ค่าปลอดภัย $W_0=2, P_0=1$ บน P-Cores):**
   - วัดเวลาเตรียมข้อมูลต่อ Batch ต่อ 1 Worker ($t_{\text{fetch}}$) และเวลาประมวลผลของ GPU ต่อ Batch ($t_{\text{gpu}}$)
   - อ่าน `/proc/<pid>/smaps_rollup` ของทุก Worker Processes เพื่อสกัด **Unique Set Size (`USS = Private_Clean + Private_Dirty`)** และ **IPC Shared Memory (`Pss_Shmem`)** — ทำให้ไม่นับซ้ำหน้าหน่วยความจำที่แชร์ร่วมกันจากการ `fork()` ของ Linux! ได้โมเดลพยากรณ์แรมที่แม่นยำสูง (คลาดเคลื่อนเพียง ~1.3% บน 3D KiTS19):
     $$\widehat{M}(W, P) = 1.10 \cdot W \cdot \Big(m_{\text{worker\_base}} + (P + 0.65) \cdot m_{\text{batch\_eff}}\Big)$$
3. **Joint Constrained Rate-Matching & Straggler-Ring Solver:**
   - คำนวณอัตราส่วนความต้องการขนาน $\omega = 1.15 \cdot \dfrac{t_{\text{fetch}}}{t_{\text{gpu}}}$
   - จำลองอัตราการป้อนข้อมูลของวง Round-Robin บนซีพียูไฮบริด (เมื่อ $W > C_P$ ความเร็วทั้งวงจะถูกจำกัดด้วย E-Core ที่มีอัตราส่วนความเร็ว $\eta_E = \frac{f_E}{f_P}\gamma_{\text{ipc}} \approx 0.56$):
     $$S_{\text{eff}}(W) = \begin{cases} W - 0.02(W-1), & 1 \le W \le C_P \\ \eta_E \cdot W - 0.05(W - C_P)^{1.5}, & W > C_P \end{cases}$$
   - เลือกคู่ $(W^*, P^*)$ ภายใต้เงื่อนไขบังคับ $\widehat{M}(W, P) \le M_{\text{budget}}$:
     - **กรณี Compute-Bound ($\omega \le C_P$):** เลือก $W^*$ **น้อยที่สุด** ที่ทำให้ $S_{\text{eff}}(W^*) \ge \omega$ (ประหยัด RAM และ CPU สูงสุดโดย GPU ยังทำงานเต็ม!)
     - **กรณี Data-Bound / Memory-Constrained:** หากงบ RAM ตึง ระบบจะ **ลด $P^* \to 1$ ก่อน** เพื่อให้คงจำนวน P-Core Workers $W^*$ ไว้ได้สูงสุดโดยไม่เกิด OOM พร้อมสั่ง `os.sched_setaffinity` ล็อก Worker ให้อยู่บน P-Cores และจำกัด `OMP_NUM_THREADS=1`
4. **Epoch-Boundary Reconfiguration & Two-Tier Safety Guard:**
   - เปลี่ยนค่าเฉพาะตอนขึ้น Epoch ใหม่ (ไร้ Mid-epoch respawn overhead)
   - หากระหว่างรันพบ $M_{\text{live}} > 0.90 \cdot M_{\text{budget}}$ (เช่น มีโปรแกรมอื่นในเครื่องแย่ง RAM กะทันหัน) ระบบจะลด $(P, W)$ ลงอัตโนมัติในรอบถัดไป และหากความเร็วหลังปรับลดลงเกิน 5% จะ **Rollback** กลับค่าที่ดีที่สุดก่อนหน้าทันที

---

## 📊 ส่วนที่ 4: ผลการทดลอง Proof-of-Concept จริงบนเครื่อง (รันเสร็จสมบูรณ์แล้ว)

> **รายละเอียดโค้ดและกราฟฉบับเต็ม:** [[02_Experiments/4_smart_dataloader_poc/experiment_summary|Exp 4: SmartDataLoader PoC]] (`Intel i5-12450HX 4P+4E`, `16GB RAM`, `RTX 3050 6GB`, Subprocess Isolation 100%)

### สรุปผลเปรียบเทียบ `SmartDataLoader` กับ 5 Baselines บน 3 สถานการณ์ที่ค่า Optimal ต่างกันชัดเจน

| สถานการณ์ทดสอบ | `B0: Default` `(W=0)` | `B1: Naive` `(CPU=12, P=2)` | `B2: DLCache` `(Rate, P=2)` | `B3: tf.data` `(Reactive, P=2)` | `B4: Plumber` `(Static LP, P=2)` | **`Ours: SmartDataLoader`** | ข้อสรุปชี้ขาด (Key Takeaway) |
|---|---|---|---|---|---|---|---|
| **S1: 2D Data-Bound**<br>`MobileNetV3 + Heavy Aug`<br>*(งบ RAM 1,400 MB)* | `87.6 img/s`<br>(76 MB) | **✖ OOM!**<br>(1,616 MB) | `303.1 img/s`<br>`(W=4,P=2)`<br>(637 MB) | `292.7 img/s`<br>`(W=4,P=2)`<br>(676 MB) | `288.9 img/s`<br>`(W=4,P=2)`<br>(743 MB) | **`348.8 img/s`** 🏆<br>**`(W*=4,P*=2)`**<br>**(614 MB)** | **เร็วที่สุดอันดับ 1 (+15% ถึง +21% เหนือ Auto-tuners อื่น และ 4.0× เหนือ Default)** เพราะล็อก 4 Workers บน P-Cores + จำกัด `OMP_NUM_THREADS=1` |
| **S2: 2D Compute-Bound**<br>`ResNet-50 + Light Aug`<br>*(งบ RAM 1,400 MB)* | `35.1 img/s`<br>(28 MB) | `36.5 img/s`<br>**(746 MB!)** | `39.9 img/s`<br>`(W=2,P=2)`<br>(130 MB) | `39.4 img/s`<br>`(W=1,P=2)`<br>(85 MB) | `43.2 img/s`<br>`(W=2,P=2)`<br>(155 MB) | **`39.5 img/s`**<br>**`(W*=1,P*=2)`**<br>**(117 MB, GPU 99.3%)** 🏆 | **ตรวจพบ $\omega=0.13$ จึงลดเหลือ `W*=1` อัตโนมัติ** เลี้ยง GPU เต็ม 99.3% โดย **ประหยัด RAM ไปถึง 84.3% (6.4×)** เทียบกับ `B1` |
| **S3: 3D Medical High-RAM**<br>`KiTS19 3-Window 3D-UNet`<br>*(งบ RAM ตึง 600 MB)* | `7.68 vol/s`<br>(108 MB) | **✖ OOM!**<br>(864 MB) | **✖ OOM!**<br>`(W=2,P=2)`<br>(622 MB) | **✖ OOM!**<br>`(W=4,P=2)`<br>(607 MB) | **✖ OOM!**<br>`(W=2,P=2)`<br>(661 MB) | **`17.46 vol/s`** 🏆<br>**`(W*=2,P*=1)`**<br>**(590 MB ≤ 600 MB)** | **เป็นระบบ Multi-worker ตัวเดียวที่รอด OOM!** เพราะยอมลด `P: 2→1` เพื่อเก็บ `W*=2` ไว้ (พยากรณ์ 582 MB vs จริง 590 MB) **เร็วกว่า B0 ถึง 2.27×** |

### ผล Ablation ยืนยันสมมติฐานทางวิศวกรรมทั้ง 2 ข้อ
1. **Ablation A (Hybrid P-Core Affinity vs E-Core Straggler):** การผูก `4W Pinned P-Cores` ทำได้ **`337.7 img/s` (`Wait 5.1 ms`)** ชนะ `4W Unpinned OS` (`308.1 img/s`, `Wait 19.8 ms`), ชนะ `6W Mixed 4P+2E` (`293.9 img/s` — เพิ่ม Worker ไปติด E-Core แล้วช้าลงจริง!), และชนะ `12W os.cpu_count()` (`234.7 img/s`, เปลือง RAM `1,679 MB`)
2. **Ablation B (Dynamic Memory-Spike Safety Guard):** เมื่อจำลองโปรแกรมอื่นแย่ง RAM กลางคันจนงบลดจาก `920 → 490 MB` ที่ Epoch 4 ระบบตรวจจับและปรับลดจาก `(W=3, P=1)` (`601 MB`) ลงมาเป็น `(W=1, P=2)` ที่รอยต่อ Epoch ทันที กดการใช้ RAM เหลือ **`398 MB < 490 MB`** ใน Epoch 5–6 โดยไม่เกิด OOM Crash!

---

## 🛡️ ส่วนที่ 5: โพยคำถาม-คำตอบดักทางอาจารย์และกรรมการ (Advisor Q&A Cheat Sheet)

1. **คำถาม:** *"ทำไมรอบนี้ถึงตัด MinatoLoader ออก ไม่เอามาเทียบแล้ว?"*
   - **คำตอบ:** *"ตามที่อาจารย์ชี้แนะรอบก่อนเลยครับ พอผมกลับไปกางนิยามปัญหาตั้งแต่ต้น (เคสงานพยากรณ์ที่โหลดช้าเพราะตั้งค่า Worker ไม่เป็น) พบว่า MinatoLoader มันแก้คนละโจทย์ คือแก้ความเหลื่อมล้ำของเวลาแปลงไฟล์ต่อชิ้น (Per-sample Skew) ซึ่งปัจจุบัน PyTorch 2.6+ ก็มี `in_order=False` มาช่วยแล้ว แถมโค้ดต้นฉบับของเขาไม่ครบและมีแค่ 1 Citation ผมจึงย้ายมาเทียบกับ 5 แนวทางสาย Auto-tuning พารามิเตอร์โดยตรง (`Default`, `CPU Heuristic`, `DLCache Rate-Matching`, `tf.data-style Reactive`, `Plumber Static LP`) ซึ่งตรงโจทย์ 100% และมีเปเปอร์อ้างอิงชัดเจนทุกตัวครับ"*
2. **คำถาม:** *"แค่หาค่า `num_workers` กับ `prefetch_factor` ทำไมไม่รัน Grid Search เหมือนเปเปอร์ `DPT`?"*
   - **คำตอบ:** *"Grid Search บนเครื่อง RAM 16GB มีจุดตาย 2 ข้อครับ: (1) เสียเวลารันลองผิดลองถูกหลายรอบ และ (2) ตอนที่ Grid Search กวาดไปลองค่าสูงๆ เช่น `(W=8, P=4)` บนข้อมูล 3D CT เครื่องจะเกิด **OOM Crash ตายกลางอากาศ** ทันที ในขณะที่ `SmartDataLoader` ของเราวัด `USS + IPC Shared Memory` จริงแค่ 10 Batches แรกใน Epoch 1 แล้วคำนวณจุดที่ปลอดภัยใต้เพดาน RAM ในรวดเดียว (One-shot Proactive) โดยแครชเป็นศูนย์ครับ"*
3. **คำถาม:** *"ถ้าอย่างนั้นขอสรุปขอบเขตเพื่อเคาะจบ (Scope Lock) ของวิทยานิพนธ์เล่มนี้มีอะไรบ้าง?"*
   - **คำตอบ:** *"ขอบเขตล็อกชัดเจนเป็น **Single-Node Python Drop-in Middleware สำหรับ PyTorch DataLoader บน Commodity Hardware (Hybrid CPU + Limited RAM)** ประกอบด้วย 3 องค์ประกอบหลัก (Hybrid P-Core Pinning, Proactive Joint `(W, P)` RAM Budgeting, และ Epoch-Boundary Safety Guard) ทดสอบกับ 5 Baselines บนงาน 2D Vision, Compute-Bound, และ 3D Medical Segmentation (KiTS19) ครับ"*
