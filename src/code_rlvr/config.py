"""Experiment configuration & TRL validation for A100 Code RLVR runs."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

_SCI_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")
_FLOAT_FIELDS = ("gpu_memory_utilization", "lora_dropout", "beta", "epsilon", "epsilon_high", "learning_rate", "warmup_ratio", "weight_decay", "sandbox_timeout_sec")
_INT_FIELDS = (
    "max_seq_length",
    "max_prompt_length",
    "max_completion_length",
    "lora_r",
    "lora_alpha",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "num_generations",
    "num_iterations",
    "max_steps",
    "logging_steps",
    "save_steps",
    "seed",
    "num_processes",
)


@dataclass
class CodeRLVRConfig:
    run_name: str
    model_name: str = "unsloth/Qwen2.5-Coder-7B-Instruct"

    # A100 40GB/80GB bf16 LoRA (higher reasoning precision than 4-bit QLoRA!)
    load_in_4bit: bool = False
    fast_inference: bool = True
    gpu_memory_utilization: float = 0.6
    max_seq_length: int = 2048
    max_prompt_length: int = 768
    max_completion_length: int = 1024

    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    use_gradient_checkpointing: str = "unsloth"

    loss_type: str = "grpo"
    importance_sampling_level: str = "sequence"
    scale_rewards: str | bool = "group"
    beta: float = 0.0
    epsilon: float = 3e-4
    epsilon_high: float = 4e-4

    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 6
    steps_per_generation: int | None = 12
    generation_batch_size: int | None = None
    num_generations: int = 6
    num_iterations: int = 2
    max_steps: int = 180

    learning_rate: float = 5e-6
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    logging_steps: int = 5
    save_steps: int = 60
    seed: int = 42
    sandbox_timeout_sec: float = 2.0

    train_data_path: str = "data/train.jsonl"
    eval_data_path: str = "data/eval.jsonl"
    output_dir: str = "outputs"
    results_dir: str = "results"
    report_to: str = "none"
    num_processes: int = 1


_KNOWN = frozenset(f.name for f in fields(CodeRLVRConfig))


def _coerce(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for k in _FLOAT_FIELDS:
        v = out.get(k)
        if isinstance(v, str) and _SCI_RE.match(v.strip()):
            out[k] = float(v.strip())
    return out


def validate_config(cfg: CodeRLVRConfig) -> None:
    if not isinstance(cfg.run_name, str) or not cfg.run_name.strip():
        raise ValueError("run_name must be non-empty.")
    for k in _INT_FIELDS:
        v = getattr(cfg, k)
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise ValueError(f"{k} must be positive int, got {v!r}.")
    for k in _FLOAT_FIELDS:
        v = getattr(cfg, k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{k} must be finite number, got {v!r}.")
    if cfg.max_prompt_length + cfg.max_completion_length > cfg.max_seq_length:
        raise ValueError("max_prompt_length + max_completion_length must not exceed max_seq_length.")
    if not (0.0 < cfg.gpu_memory_utilization <= 1.0):
        raise ValueError("gpu_memory_utilization must be in (0.0, 1.0].")
    if cfg.epsilon <= 0.0 or cfg.epsilon_high < cfg.epsilon:
        raise ValueError("Require 0 < epsilon <= epsilon_high.")
    if cfg.steps_per_generation is not None and cfg.generation_batch_size is not None:
        raise ValueError("Set only one of steps_per_generation or generation_batch_size.")
    global_bs = cfg.per_device_train_batch_size * cfg.num_processes
    gen_bs = cfg.generation_batch_size or global_bs * (cfg.steps_per_generation or cfg.gradient_accumulation_steps)
    if gen_bs % cfg.num_generations != 0:
        raise ValueError(f"generation_batch_size ({gen_bs}) must be divisible by num_generations ({cfg.num_generations}).")


def load_config(path: str | Path) -> CodeRLVRConfig:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {p}.")
    unknown = sorted(set(raw) - _KNOWN)
    if unknown:
        raise ValueError(f"Unknown config key(s): {unknown}")
    cfg = CodeRLVRConfig(**_coerce(raw))
    validate_config(cfg)
    return cfg


def config_to_dict(cfg: CodeRLVRConfig) -> dict[str, Any]:
    return asdict(cfg)
