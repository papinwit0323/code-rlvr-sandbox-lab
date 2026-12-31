"""Unbiased pass@k estimator from Chen et al. (Codex, 2021)."""

from __future__ import annotations

import math


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute exact unbiased `pass@k` for one task given `n` samples and `c` passing samples."""
    if n <= 0 or k <= 0:
        raise ValueError("n and k must be positive.")
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n}).")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def mean_pass_at_k(num_samples: list[int], num_correct: list[int], k: int) -> float:
    if len(num_samples) != len(num_correct) or not num_samples:
        return 0.0
    return sum(estimate_pass_at_k(n, c, k) for n, c in zip(num_samples, num_correct)) / len(num_samples)
