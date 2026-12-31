"""Plots for Code RLVR (GRPO vs GSPO): reward curves and pass@1 / pass@5 bars."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_COLORS = {"base": "#6c757d", "grpo": "#0072B2", "gspo": "#009E73"}
RUN_ORDER = ("base", "grpo", "gspo")


def generate_code_plots(results_dir: str | Path, out_dir: str | Path | None = None) -> list[Path]:
    res_dir = Path(results_dir)
    if not res_dir.exists():
        return []
    target = Path(out_dir) if out_dir is not None else res_dir / "figures"
    target.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Reward curves
    metrics: dict[str, list[dict[str, Any]]] = {}
    for d in sorted(res_dir.iterdir()):
        mf = d / "metrics.jsonl"
        if d.is_dir() and mf.exists():
            rows = [json.loads(l) for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()]
            if rows:
                metrics[d.name] = rows
    if metrics:
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        try:
            for run in sorted(metrics, key=lambda n: (RUN_ORDER.index(n) if n in RUN_ORDER else 99, n)):
                xs, ys = [], []
                for r in metrics[run]:
                    s, v = r.get("step"), r.get("unit_test_reward")
                    if isinstance(s, (int, float)) and isinstance(v, (int, float)) and math.isfinite(v):
                        xs.append(float(s))
                        ys.append(float(v))
                if xs:
                    ax.plot(xs, ys, marker="o", linewidth=2.0, label=run.upper(), color=RUN_COLORS.get(run, "#D55E00"))
            ax.set_xlabel("Step")
            ax.set_ylabel("Unit-Test Reward (max 2.0)")
            ax.set_title("MBPP Sandboxed Unit-Test Reward vs Step", fontsize=12, fontweight="bold")
            ax.grid(True, alpha=0.25)
            ax.legend(frameon=False)
            p1 = target / "unit_test_rewards.png"
            fig.savefig(p1, dpi=160, bbox_inches="tight")
            created.append(p1)
        finally:
            plt.close(fig)

    # 2. pass@1 / pass@5 bar chart
    evals: dict[str, dict[str, Any]] = {}
    for d in sorted(res_dir.iterdir()):
        ef = d / "eval.json"
        if d.is_dir() and ef.exists():
            evals[d.name] = json.loads(ef.read_text(encoding="utf-8"))
    if evals:
        runs = sorted(evals, key=lambda n: (RUN_ORDER.index(n) if n in RUN_ORDER else 99, n))
        p_keys = ["pass@1", "pass@5"]
        x = np.arange(len(p_keys))
        width = 0.78 / max(len(runs), 1)
        fig, ax = plt.subplots(figsize=(7.6, 4.5))
        try:
            for i, run in enumerate(runs):
                vals = [float(evals[run].get(k, 0.0)) * 100.0 for k in p_keys]
                offset = (i - (len(runs) - 1) / 2.0) * width
                bars = ax.bar(x + offset, vals, width, label=run.upper(), color=RUN_COLORS.get(run, "#D55E00"))
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
            ax.set_xticks(x)
            ax.set_xticklabels(p_keys)
            ax.set_ylim(0, 112)
            ax.set_ylabel("MBPP Unbiased Pass Rate (%)")
            ax.set_title("Qwen2.5-Coder-7B on Held-Out MBPP Test Split", fontsize=12, fontweight="bold", pad=16)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(frameon=False, ncol=min(len(runs), 3), loc="upper center", bbox_to_anchor=(0.5, 1.02))
            p2 = target / "pass_at_k.png"
            fig.savefig(p2, dpi=160, bbox_inches="tight")
            created.append(p2)
        finally:
            plt.close(fig)

    return created
