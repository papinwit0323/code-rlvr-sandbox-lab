"""Unsloth + TRL GRPO/GSPO runner for A100 bf16 Qwen2.5-Coder-7B-Instruct."""

from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

from code_rlvr.config import CodeRLVRConfig, config_to_dict, validate_config
from code_rlvr.rewards import build_reward_funcs


_STRICT_GRPO_KEYS: frozenset[str] = frozenset(
    {
        "loss_type",
        "importance_sampling_level",
        "scale_rewards",
        "beta",
        "epsilon",
        "epsilon_high",
        "num_generations",
        "num_iterations",
        "steps_per_generation",
        "gradient_accumulation_steps",
    }
)


def build_grpo_kwargs(cfg: CodeRLVRConfig, supported_params: frozenset[str] | None = None) -> dict[str, Any]:
    validate_config(cfg)
    kwargs: dict[str, Any] = {
        "output_dir": str(Path(cfg.output_dir) / cfg.run_name),
        "learning_rate": cfg.learning_rate,
        "warmup_ratio": cfg.warmup_ratio,
        "weight_decay": cfg.weight_decay,
        "logging_steps": cfg.logging_steps,
        "save_steps": cfg.save_steps,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "num_generations": cfg.num_generations,
        "num_iterations": cfg.num_iterations,
        "max_prompt_length": cfg.max_prompt_length,
        "max_completion_length": cfg.max_completion_length,
        "max_steps": cfg.max_steps,
        "loss_type": cfg.loss_type,
        "importance_sampling_level": cfg.importance_sampling_level,
        "scale_rewards": cfg.scale_rewards,
        "beta": cfg.beta,
        "epsilon": cfg.epsilon,
        "epsilon_high": cfg.epsilon_high,
        "use_vllm": cfg.fast_inference,
        "remove_unused_columns": False,
        "bf16": True,
        "seed": cfg.seed,
        "report_to": cfg.report_to,
    }
    if cfg.fast_inference:
        kwargs["vllm_mode"] = "colocate"
    if cfg.steps_per_generation is not None:
        kwargs["steps_per_generation"] = cfg.steps_per_generation
    elif cfg.generation_batch_size is not None:
        kwargs["generation_batch_size"] = cfg.generation_batch_size

    if supported_params is not None:
        if "max_prompt_length" not in supported_params:
            kwargs.pop("max_prompt_length", None)
        if "warmup_ratio" not in supported_params and "warmup_steps" in supported_params:
            kwargs["warmup_steps"] = cfg.warmup_ratio
            kwargs.pop("warmup_ratio", None)
        if "use_vllm" not in supported_params:
            kwargs.pop("use_vllm", None)
            kwargs.pop("vllm_mode", None)
        elif "vllm_mode" not in supported_params:
            kwargs.pop("vllm_mode", None)
        for k in list(kwargs):
            if k not in supported_params and k not in _STRICT_GRPO_KEYS:
                kwargs.pop(k)
    return kwargs


def run_training(cfg: CodeRLVRConfig) -> Path:
    validate_config(cfg)
    results_dir = Path(cfg.results_dir) / cfg.run_name
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")

    # CRITICAL: import unsloth BEFORE torch/datasets/transformers/trl
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    out_dir = Path(cfg.output_dir) / cfg.run_name
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    load_kw: dict[str, Any] = {
        "model_name": cfg.model_name,
        "max_seq_length": cfg.max_seq_length,
        "load_in_4bit": cfg.load_in_4bit,
        "fast_inference": cfg.fast_inference,
        "max_lora_rank": cfg.lora_r,
    }
    if cfg.fast_inference:
        load_kw["gpu_memory_utilization"] = cfg.gpu_memory_utilization

    try:
        model, tokenizer = FastLanguageModel.from_pretrained(**load_kw)
    except Exception as exc:
        if cfg.fast_inference:
            raise RuntimeError(
                f"Failed to load model with vLLM fast_inference=True ({type(exc).__name__}: {exc}). "
                "Re-run with --no-fast-inference to fall back to standard Unsloth/HF generation."
            ) from exc
        raise

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        target_modules=cfg.target_modules,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        use_gradient_checkpointing=cfg.use_gradient_checkpointing,
        random_state=cfg.seed,
    )

    rows = [json.loads(l) for l in Path(cfg.train_data_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    hf_ds = Dataset.from_list(rows)
    supported = frozenset(inspect.signature(GRPOConfig.__init__).parameters)
    grpo_kwargs = build_grpo_kwargs(cfg, supported_params=supported)
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        bf16_ok = torch.cuda.is_bf16_supported()
        grpo_kwargs["bf16"] = bf16_ok
        grpo_kwargs["fp16"] = not bf16_ok
        torch.cuda.reset_peak_memory_stats()
    grpo_args = GRPOConfig(**grpo_kwargs)

    t0 = time.monotonic()

    class _Logger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if cuda_available else None
            rec = {
                "step": int(state.global_step),
                "loss": logs.get("loss"),
                "reward_mean": logs.get("reward"),
                "reward_std": logs.get("reward_std"),
                "unit_test_reward": logs.get("rewards/unit_test_reward_func/mean"),
                "format_reward": logs.get("rewards/format_reward_func/mean"),
                "syntax_reward": logs.get("rewards/syntax_reward_func/mean"),
                "completion_length_mean": logs.get("completions/mean_length"),
                "kl": logs.get("kl"),
                "grad_norm": logs.get("grad_norm"),
                "learning_rate": logs.get("learning_rate"),
                "peak_vram_gb": peak_vram,
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=build_reward_funcs(timeout_sec=cfg.sandbox_timeout_sec),
        args=grpo_args,
        train_dataset=hf_ds,
        callbacks=[_Logger()],
    )
    trainer.train()

    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    (out_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False), encoding="utf-8")
    elapsed = time.monotonic() - t0
    meta = {
        "run_name": cfg.run_name,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else None,
        "est_cu_low": round((elapsed / 3600) * 10.0, 2),
        "est_cu_high": round((elapsed / 3600) * 13.0, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (results_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return adapter_dir
