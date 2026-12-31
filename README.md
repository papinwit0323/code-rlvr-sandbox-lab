# Code RLVR Sandbox Lab: `Qwen2.5-Coder-7B` (`GRPO` vs `GSPO` + Python Unit-Test Sandbox)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/papinwit0323/code-rlvr-sandbox-lab/blob/main/notebooks/colab_a100_code_rlvr.ipynb)

> **Status:** Codebase, Thai learning guide, and turnkey Colab A100 notebook are complete and CPU-tested. Live A100 benchmark runs are pending; all metric cells below are marked `TBD`.

An **A100-grade Autonomous Coding Agent RLVR** lab fine-tuning **`unsloth/Qwen2.5-Coder-7B-Instruct`** in **16-bit `bf16` LoRA** (`load_in_4bit: false`) comparing **GRPO** vs. **GSPO** on **`google-research-datasets/mbpp` (`sanitized`)**, verified by a **2-layer AST-guarded isolated Python subprocess sandbox** with **graded unit-test rewards** and **exact unbiased `pass@1` / `pass@5` evaluation**.

Eighth project in my **8-domain AI Engineer Portfolio**:
1. [text2sql-rlvr-lab](https://github.com/papinwit0323/text2sql-rlvr-lab) — LLM Reasoning RLVR (`GRPO` / `Dr. GRPO` / `GSPO`, SQLite)
2. [vlm-chart-rlvr-lab](https://github.com/papinwit0323/vlm-chart-rlvr-lab) — Multimodal VLM RLVR (`Qwen3-VL-8B` + `ChartQA`)
3. [thai-whisper-asr-lab](https://github.com/papinwit0323/thai-whisper-asr-lab) — Speech / Audio AI (`whisper-large-v3-turbo` Thai LoRA)
4. [rag-matryoshka-lab](https://github.com/papinwit0323/rag-matryoshka-lab) — RAG Vector Search (`MatryoshkaLoss`, 12× RAM)
5. [prompt-guardrail-lab](https://github.com/papinwit0323/prompt-guardrail-lab) — AI Safety Firewall *(real **+0.207 OOD AUC** finding!)*
6. [tool-calling-dpo-lab](https://github.com/papinwit0323/tool-calling-dpo-lab) — AI Agent Function Calling (`SFT → DPO`)
7. [llm-distill-speedup-lab](https://github.com/papinwit0323/llm-distill-speedup-lab) — LLM Compression (`Qwen2.5-3B → 0.5B` Logit KD)
8. **`code-rlvr-sandbox-lab`** — Autonomous Code RLVR (`7B Coder bf16`, Python Unit-Test Sandbox, `pass@k`)

Deep-dive Thai learning guide: [docs/LEARN_CODE_RLVR_SANDBOX.md](docs/LEARN_CODE_RLVR_SANDBOX.md).

---

## Architecture

```mermaid
flowchart LR
    A["MBPP (sanitized)\ntrain+val (120+43) / 257 test"] --> B["AST Func-Name Hint\n(zero answer leakage)"]
    B --> C["Qwen2.5-Coder-7B (bf16)\nUnsloth + vLLM Rollouts"]
    C --> D["Layer 1: AST Safety Guard\nBlocks os/sys/open/eval/subprocess"]
    D --> E["Layer 2: Isolated Subprocess\npython -I -S, env={}, 2s timeout"]
    E --> F["Graded Unit-Test Reward\n(partial pass shaping + 2.0 full)"]
    F --> G["GRPO vs GSPO\n(num_iterations=2, beta=0.0)"]
    G --> H["Unbiased pass@1 / pass@5\n(Codex estimator)"]
```

---

## Compute Budget (Colab A100 40GB / 80GB)

| Stage | Est. Time (A100) | Est. CU |
| --- | --- | --- |
| Smoke test (`configs/smoke.yaml`, 10 steps) | ~3–5 min | ~0.5–1 CU |
| Base `pass@1`/`pass@5` eval (257 tasks × 5) | ~6–10 min | ~1–2 CU |
| `grpo` (180 steps, bf16 LoRA) + eval | ~40–55 min | ~8–11 CU |
| `gspo` (180 steps, bf16 LoRA) + eval | ~40–55 min | ~8–11 CU |
| **Full 2-way comparison** | **~1.5–2.0 hr** | **~18–25 CU** |

---

## Results (Placeholder — Pending A100 Run)

| Model | `pass@1` | `pass@5` | Peak VRAM (GB) | Est. CU |
| --- | --- | --- | --- | --- |
| `base` (`Qwen2.5-Coder-7B-Instruct`) | TBD | TBD | TBD | — |
| `grpo` (token IS, `ε=0.2`) | TBD | TBD | TBD | TBD |
| `gspo` (sequence IS, `ε=3e-4 / 4e-4`) | TBD | TBD | TBD | TBD |
