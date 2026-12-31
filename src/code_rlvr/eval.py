"""Unbiased pass@1 / pass@5 MBPP evaluation on held-out test split."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from code_rlvr.metrics import mean_pass_at_k
from code_rlvr.prompts import parse_code_completion
from code_rlvr.sandbox import run_unit_tests_sandboxed


def run_eval(
    run_name: str,
    model_name: str = "unsloth/Qwen2.5-Coder-7B-Instruct",
    adapter_path: str | None = None,
    eval_data_path: str | Path = "data/eval.jsonl",
    results_dir: str | Path = "results",
    num_samples_per_task: int = 5,
    temperature: float = 0.6,
    max_seq_length: int = 2048,
    max_new_tokens: int = 768,
    timeout_sec: float = 2.0,
) -> dict[str, Any]:
    from unsloth import FastLanguageModel
    import torch

    out_dir = Path(results_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(l) for l in Path(eval_data_path).read_text(encoding="utf-8").splitlines() if l.strip()]

    if adapter_path is not None and not Path(adapter_path).exists():
        raise FileNotFoundError(f"Adapter path not found: {adapter_path}")
    target = str(adapter_path) if adapter_path else model_name
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=target,
        max_seq_length=max_seq_length,
        load_in_4bit=False,
        fast_inference=False,
    )
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    FastLanguageModel.for_inference(model)
    device = next(model.parameters()).device

    n_list: list[int] = []
    c_list: list[int] = []
    statuses: Counter[str] = Counter()
    t0 = time.monotonic()

    with (out_dir / "eval_predictions.jsonl").open("w", encoding="utf-8") as f:
        for idx, task in enumerate(tasks, start=1):
            prompt_text = tokenizer.apply_chat_template(
                task["prompt"], tokenize=False, add_generation_prompt=True
            )
            inp = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=max_seq_length - max_new_tokens).to(device)
            p_len = inp["input_ids"].shape[1]
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": (num_samples_per_task > 1),
                "num_return_sequences": num_samples_per_task,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if num_samples_per_task > 1:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.95
            with torch.inference_mode():
                outs = model.generate(**inp, **gen_kwargs)
            correct_i = 0
            sample_logs = []
            for seq in outs:
                txt = tokenizer.decode(seq[p_len:], skip_special_tokens=True)
                parsed = parse_code_completion(txt)
                if not parsed.has_code or parsed.duplicate_tags:
                    statuses["no_code"] += 1
                    sample_logs.append({"status": "no_code", "pass_rate": 0.0})
                    continue
                res = run_unit_tests_sandboxed(
                    parsed.code, task["test_list"], test_imports=task.get("test_imports", []), timeout_sec=timeout_sec
                )
                statuses[res.status] += 1
                if res.status == "all_passed":
                    correct_i += 1
                sample_logs.append({"status": res.status, "pass_rate": res.pass_rate})

            n_list.append(num_samples_per_task)
            c_list.append(correct_i)
            f.write(json.dumps({"task_id": task.get("task_id"), "correct": correct_i, "n": num_samples_per_task, "samples": sample_logs}) + "\n")
            if idx % 25 == 0 or idx == len(tasks):
                running_p1 = mean_pass_at_k(n_list, c_list, 1) * 100.0
                elapsed = time.monotonic() - t0
                print(f"[{run_name}] {idx}/{len(tasks)} tasks | running pass@1={running_p1:.1f}% | elapsed={elapsed:.1f}s", flush=True)

    summary: dict[str, Any] = {
        "run_name": run_name,
        "num_tasks": len(tasks),
        "n_samples": num_samples_per_task,
        "pass@1": round(mean_pass_at_k(n_list, c_list, 1), 5),
        f"pass@{num_samples_per_task}": round(mean_pass_at_k(n_list, c_list, num_samples_per_task), 5),
        "status_counts": dict(sorted(statuses.items())),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    (out_dir / "eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
