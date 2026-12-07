---
tags:
  - advisor-meeting
  - presentation
  - thesis-direction
aliases:
  - Advisor Update Dec 2026
---

# 🎤 แผนอัปเดตอาจารย์ที่ปรึกษา (Advisor Update Brief — Dec 2026)

> **Parent MOC:** [[00_Master_Dashboard]] | **Diary:** [[02_Research_Diary]]
> **ธีมหลักที่นำเสนอ:** *"Profile-Once, Low-Overhead End-to-End Optimization สำหรับ 3D Medical Training Pipeline บน Commodity Hardware"*

---

## 🎯 โครงสร้างการเล่าเรื่อง (4 ส่วน จบใน 10–15 นาที)

### ส่วนที่ 1: ปิดจ๊อบบทเรียนจาก Auto-Tuning เดิม (Why Profile-Once > Continuous Python Scaling)
- **สิ่งที่เล่า:**
  - จากการทดลองก่อนหน้า (Exp 3.3 C1/C2 และ Exp 3.4 Worker Sweep) เราได้ข้อสรุปชัดเจนว่า การคอยเพิ่ม-ลด Python Worker กลางอากาศมี Overhead สูง (Process Spawn + Sawtooth + Lock Contention เมื่อล้นไป E-Cores)
  - ดังนั้นเราจึงยกระดับแนวคิดของวิทยานิพนธ์มาเป็นแก่นเดียวกันคือ **"Profile-Once / Lightweight Stateful Optimization"** — เรียนรู้แค่ครั้งเดียวตอนเริ่มแล้วล็อกค่าไว้ทำงานแบบ Zero-overhead แทนที่จะคอยปรับกลางอากาศตลอดเวลา
- **ประโยคเชื่อม:** *"พอเราเอาหลักคิด Profile-Once นี้ไปส่องโค้ดจริงของ MinatoLoader เลยเจอจุดบอดใหญ่ที่แก้แล้วได้ผลชัดมากครับ!"*

---

### ส่วนที่ 2: Contribution ใหม่ฝั่ง DataLoader — Stateful Flag-Based Fast/Slow Routing (Exp 3.5)
- **เปิดกราฟ 1:** [fig1_sample_slowness_consistency.png](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/results/plots/fig1_sample_slowness_consistency.png)
- **เปิดกราฟ 1B (สถิติ Dataset & Pareto Imbalance):** [fig3_dataset_imbalance_and_stats.png](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/results/plots/fig3_dataset_imbalance_and_stats.png)
- **เปิดกราฟ 2 (Throughput & Wasted Time):** [fig2_stateless_vs_stateful_benchmark.png](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/results/plots/fig2_stateless_vs_stateful_benchmark.png)
- **เปิดกราฟ 2B (% CPU Waste, % Recomputed Samples & Wall-Clock Saved):** [fig4_duplicate_work_waste_breakdown.png](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.5_stateful_flag_routing/results/plots/fig4_duplicate_work_waste_breakdown.png)
- **จุดที่ต้องเน้นให้อาจารย์เห็น:**
  1. **บั๊ก 3 เด้งใน MinatoLoader ต้นฉบับ:**
     - โค้ด GitHub ตั้ง `timeout=2.0s` ใหญ่เกินไปจนไม่เคยทำงานเลย (3 Slow Workers ว่างงาน 100%)
     - พอเปิด `Stateless P75 Timeout` ตามเปเปอร์ กลับ**ช้าลงกว่าเดิม** เพราะ Fast Worker ทำไปจน Timeout แล้วโยนทิ้ง (Double Computation) + เกิด Python Zombie Threads กิน CPU ฟรี + ลืมทุก Epoch (5 Epochs เกิด **90 Timeouts**, สูญเสีย CPU ฟรี **37.43 วินาที!**)
  2. **หลักฐานจากข้อมูลจริง (KiTS19):** ขนาดไฟล์ต่างกัน **6.1×** (`40.8–250.0 MB`), ขนาดไฟล์ vs เวลาประมวลผล **$r = 0.934$**, Pass 1 vs Pass 2 **$r = 0.974$**, กลุ่มรูปช้า Top 25% ซ้ำกัน **100.0% (10/10 รูปเดิมเป๊ะ!)**
  3. **ผลลัพธ์ของวิธีเรา (Stateful Flag Routing):**
     - Epoch 1 จับเวลาจริงครั้งเดียว (`P75 = 420.6 ms`) ปักธง `slow_flags[idx] = 1` ใน Shared Memory (ใช้ RAM แค่ **39 ไบต์!**)
     - ตั้งแต่ Epoch 2 โยนรูปช้าเข้า `slow_queue` ทันทีแบบ $O(1)$ $\to$ **Wasted CPU ลดจาก 37.43s เหลือ 0.0s (-100%)**
     - **Throughput พุ่งแตะ `17.97 img/s` (Peak E4–E5) เร็วกว่า Original Minato (`14.19`) +26.6% และเร็วกว่า Stateless P75 (`12.90`) +39.3%!**

---

### ส่วนที่ 3: รับลูกไอเดียอาจารย์ — Dynamic Validation Scheduling & Amdahl's Law (Exp 3.6)
- **เปิดกราฟ 3:** [fig1_dynamic_val_schedule_on_loss.png](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.6_dynamic_validation/results/plots/fig1_dynamic_val_schedule_on_loss.png)
- **เปิดกราฟ 4:** [fig2_end_to_end_pipeline_speedup.png](file:///home/mew/Desktop/mew/study/Master%20degree/thesis/02_Experiments/3_minatoloader_baseline/3.6_dynamic_validation/results/plots/fig2_end_to_end_pipeline_speedup.png)
- **จุดที่ต้องเน้นให้อาจารย์เห็น:**
  1. **Amdahl's Law ในงาน 3D Medical AI:** 1 Validation (41 เคส 3D Sliding Window) ใช้เวลาจริงถึง **`9.69 นาที` (`581.3s`)** ถ้า Validate ทุก Epoch เวลา 100 Epochs จะพุ่งถึง `16.22 ชม.` (Validation กินเวลา >99%!)
  2. **เราทำทั้ง 2 แบบตามไอเดียอาจารย์:**
     - **Progressive (Coarse→Fine: `10→5→2` หรือ `10→5→1`):** ลดเวลา 100 Epochs จาก `16.22 ชม.` เหลือ **`3.46 ชม.` (-78.6%!)** โดยที่ช่วง 20 Epochs สุดท้ายได้ตรวจ Checkpoint ถี่กว่า `Fixed K=5` ถึง **2.5 เท่า (10/20 vs 4/20)**
     - **Loss-Aware Adaptive:** จับความชัน EMA Training Loss อัตโนมัติ (ไม่ต้องกำหนดรอบล่วงหน้า) ช่วง Loss ลงไวจะ Validate ห่าง พอ Loss เริ่มนิ่งค่อยปรับมาถี่เอง (ประหยัดเวลา **~60%** บน 25-Epoch Real Trace)
  3. **Synergy กับ MinatoLoader:** ยิ่ง Validate น้อยลงในช่วยแรก ยิ่งลดจำนวนครั้งที่ Queue อิ่มตัวจนเกิด Lock Contention ด้วย!

---

### ส่วนที่ 4: คำถามขอคำยืนยันทิศทางจากอาจารย์ (Ask for Alignment)
1. **ขอยืนยัน Scope หลักของเล่ม Thesis:**
   - เสนอมัดรวมเป็น **"Lightweight Profile-Once Optimization Framework for 3D Medical Training Pipelines"** 3 เสาหลัก:
     1. *Hardware-Aware Startup Worker Selection* (P-Core Sweet Spot + วินิจฉัย Lock Contention)
     2. *Stateful Flag-Based Fast/Slow Routing* (แก้จุดบอด MinatoLoader, +27%–39% Throughput, 0s Wasted Timeout)
     3. *Dynamic / Loss-Aware Validation Scheduling* (แก้คอขวด Amdahl's Law, ลด End-to-End Time ~75–79%)
2. **เรื่อง Unified Memory (Mac / Apple Silicon):**
   - แจ้งอาจารย์ตรงๆ ว่ายังติดเรื่องจัดหาอุปกรณ์/จอภาพ ถามอาจารย์ว่า **"ใน Scope ปริญญาโท ถ้าเราเจาะลึก 3 เสาหลักบน Commodity CUDA (3D Medical CT + ลองขยายเทสเพิ่มอีก 1 Dataset หรือหลาย Workload) จะเพียงพอและแข็งแรงพอสำหรับจบเล่มไหม หรืออาจารย์ยังอยากให้ทำ Unified Memory เป็น Phase สุดท้ายด้วย?"**

---

## 🛡️ เตรียมคำตอบเผื่ออาจารย์ซักถาม (Quick Q&A)

- **Q: "ถ้าข้อมูลเป็น Dataset ใหม่ที่มี 10,000 รูป หรือสุ่ม Augmentation แบบเปลี่ยนความช้าทุกรอบ Flag จะยังใช้ได้ไหม?"**
  - **A:** "เรื่อง RAM 10,000 รูปใช้แค่ `10 KB` เองครับ ส่วนถ้าความช้าเปลี่ยนตาม Augmentation เราสามารถทำ **Periodic Re-profiling** (เช่น ล้าง Flag และ Profile ใหม่ทุกๆ 20 Epochs) หรือใช้ **EMA Running Time** ต่อ sample แทนการปักถาวรครั้งเดียวได้ครับ"
- **Q: "ทำไม Stateful Flag ใน Epoch 2–3 ถึงเพิ่งไต่ขึ้นไปแตะ 18 img/s ใน Epoch 4–5?"**
  - **A:** "เพราะในโค้ด MinatoLoader เดิมมีเงื่อนไข `slow_processed_queue.qsize() > 5` ถึงจะเริ่มดึงของจาก Slow Queue มาประกอบ Batch ครับ พอเข้า Epoch 3–4 คิว Slow สะสมเกิน 5 ชิ้นแล้ว ทั้ง 4 Fast Workers และ 3 Slow Workers เลยป้อนข้อมูลพร้อมกันเต็มสูบครับ (ซึ่งเรายังจูน threshold ตรงนี้ให้ดึงเร็วขึ้นได้อีกในขั้นต่อไปครับ!)"
- **Q: "Loss-Aware Adaptive รู้ได้ไงว่าจะไม่พลาดจุดที่ Validation Overfit ก่อนที่ Train Loss จะนิ่ง?"**
  - **A:** "เรากำหนดเพดานสูงสุด (Max Interval Cap เช่น ไม่เกิน 8–10 Epochs) เพื่อให้มีการเช็ค Validation เป็นระยะเสมอในช่วงต้น และเมื่อ Train Loss เริ่มนิ่ง (ซึ่งเป็นสัญญาณเริ่มต้นของ Overfitting/Memorization) ระบบจะรีบลด Interval ลงมาเป็นทุก 1–2 Epochs ทันทีครับ"
