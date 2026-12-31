# คู่มือเรียนรู้เจาะลึก: Code RLVR Agent & Sandboxed Unit-Test Verification

โปรเจกต์ `code-rlvr-sandbox-lab` ใช้ **Colab A100** เทรน **`Qwen2.5-Coder-7B-Instruct` แบบ 16-bit `bf16` LoRA** ด้วย **GSPO vs GRPO** โดยใช้ **Python Unit Tests จริงเป็น Reward** และวัดผลด้วย **Unbiased `pass@1` & `pass@5`** บน `MBPP`

---

## 1. ทำไมห้ามใช้ `exec(code)` ตรง ๆ ในโปรเซสเทรน?

โมเดลที่เทรนด้วย RL จะลองผิดลองถูกหลายพันรอบ — และจะเจอเคสเหล่านี้แน่นอน:
1. **Infinite loop (`while True: pass`)** → เทรนค้างทั้งคืน เสีย A100 CU ฟรี!
2. **`sys.exit(0)` / `os._exit(1)`** → ปิดทั้ง training job ทันที!
3. **`os` / `subprocess` / `open()`** → อาจเผลอลบ checkpoint หรืออ่าน token จาก environment!

**การป้องกัน 2 ชั้นใน `src/code_rlvr/sandbox.py`:**
- **ชั้นที่ 1 (AST Static Guard):** แกะ AST ตรวจก่อนรัน — บล็อก `os`, `sys`, `subprocess`, `socket`, `urllib`, `requests`, `shutil`, `pathlib`, `ctypes`, `open`, `eval`, `exec`, `__import__`
- **ชั้นที่ 2 (Isolated Subprocess):** รันใน **`python -I -S`** ที่ **ล้าง `env={}` หมด** (ไม่เห็น `HF_TOKEN`/`GH_TOKEN`!) พร้อม hard timeout `2.0s`

---

## 2. กับดักของ MBPP: อย่าลืมบอกชื่อฟังก์ชัน (โดยไม่รั่วเฉลย!)

ดู `infer_function_name` ใน `src/code_rlvr/prompts.py`:
- คำถาม MBPP มักเขียนว่า *"Write a function to find shared elements."* โดยไม่ระบุชื่อฟังก์ชัน
- แต่ unit test ซ่อนเรียก `assert similar_elements(...) == (4,)`!
- ถ้าไม่บอกชื่อ `similar_elements` โมเดลอาจเขียน `def shared(...)` แล้วโดน `NameError` ได้ `0.0` ฟรี!
- **วิธีแก้ที่สะอาด:** ใช้ AST ดึง **เฉพาะชื่อฟังก์ชัน** จาก `test_list[0]` มาใส่ prompt (ห้ามหลุดค่าเฉลย `(4,)`!)

---

## 3. ทำไม **Graded Partial Reward** ดีกว่า Binary `0/1`?

- โค้ดที่ผ่าน **2 จาก 3 test** ดีกว่าโค้ดที่ `SyntaxError` หรือ `0/3` มาก
- เราจึงให้รางวัลแบบไล่ระดับ (`unit_test_reward_func` ใน `rewards.py`):
  - `all_passed`: **`2.00`**
  - `partial_pass`: **`1.20 * (passed / total)`**
  - `failed` / `timeout` / `forbidden_code`: **`0.00`**
- ทำให้กลุ่ม rollout มี **reward variance** ชัดเจนขึ้น และ RL เรียนรู้เร็วกว่ามาก!

---

## 4. สูตร Unbiased `pass@k` (Codex Paper — Chen et al., 2021)

$$\mathrm{pass@}k = \mathbb{E}\!\left[1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}\right]$$

- `n` = จำนวนคำตอบที่สุ่มต่อโจทย์ (`5`)
- `c` = จำนวนคำตอบที่ผ่านทุก unit test
- สูตรนี้แก้ bias ของการสุ่มซ้ำแล้ววัดว่า *"ถ้าให้โมเดลลอง `k` ครั้ง โอกาสแก้ถูกอย่างน้อย 1 ครั้งคือเท่าไร"* (ดู `src/code_rlvr/metrics.py`)

---

## 5. ทำไม A100 ถึงเหมาะกับ `load_in_4bit: false` (`bf16` LoRA)?

- บน A100 (40GB/80GB) เราโหลด **`Qwen2.5-Coder-7B-Instruct` แบบเต็ม 16-bit `bf16`** (~14 GB) ได้โดยไม่ต้องบีบ 4-bit!
- Precision ของ logits และ gradients ใน 16-bit คมกว่ามากสำหรับงาน code reasoning & GSPO clipping (`epsilon = 3e-4, 4e-4`)
