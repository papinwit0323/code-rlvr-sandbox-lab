"""Composable TRL reward functions for sandboxed Python unit-test RLVR."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from code_rlvr.prompts import parse_code_completion
from code_rlvr.sandbox import check_code_safety, run_unit_tests_sandboxed


def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "\n".join(
            str(m.get("content", "")) for m in completion if isinstance(m, dict) and m.get("role", "assistant") == "assistant"
        )
    return ""


def format_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    """+0.10 clean <think>, +0.15 clean <code_python> (max 0.25)."""
    scores: list[float] = []
    for c in completions:
        p = parse_code_completion(_extract_text(c))
        s = 0.0
        if p.has_think and not p.duplicate_tags:
            s += 0.10
        if p.has_code and not p.duplicate_tags and not p.has_trailing_junk:
            s += 0.15
        scores.append(s)
    return scores


def syntax_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    """+0.25 if extracted Python passes AST syntax & safety checks."""
    scores: list[float] = []
    for c in completions:
        p = parse_code_completion(_extract_text(c))
        if not p.has_code or p.duplicate_tags:
            scores.append(0.0)
            continue
        ok, _ = check_code_safety(p.code)
        scores.append(0.25 if ok else 0.0)
    return scores


def unit_test_reward_func(
    completions: list[Any],
    test_list: list[list[str]],
    test_imports: list[list[str]] | None = None,
    timeout_sec: float = 2.0,
    **kwargs: Any,
) -> list[float]:
    """Graded reward (0.0 -> 2.0): proportional to passed tests + full-pass bonus!"""
    imps_list = test_imports if test_imports is not None else [[] for _ in completions]
    scores: list[float] = []
    for c, tests, imps in zip(completions, test_list, imps_list):
        p = parse_code_completion(_extract_text(c))
        if not p.has_code or p.duplicate_tags:
            scores.append(0.0)
            continue
        res = run_unit_tests_sandboxed(p.code, tests, test_imports=imps, timeout_sec=timeout_sec)
        if res.status == "all_passed":
            scores.append(2.0)
        elif res.status == "partial_pass":
            scores.append(round(1.2 * res.pass_rate, 4))  # Smooth dense shaping below full pass
        else:
            scores.append(0.0)
    return scores


def build_reward_funcs(timeout_sec: float = 2.0) -> list[Callable[..., list[float]]]:
    def _fmt(completions: list[Any], **kwargs: Any) -> list[float]:
        return format_reward_func(completions, **kwargs)

    def _syn(completions: list[Any], **kwargs: Any) -> list[float]:
        return syntax_reward_func(completions, **kwargs)

    def _ut(completions: list[Any], test_list: list[list[str]], test_imports: list[list[str]] | None = None, **kwargs: Any) -> list[float]:
        return unit_test_reward_func(completions, test_list=test_list, test_imports=test_imports, timeout_sec=timeout_sec, **kwargs)

    _fmt.__name__ = "format_reward_func"
    _syn.__name__ = "syntax_reward_func"
    _ut.__name__ = "unit_test_reward_func"
    return [_fmt, _syn, _ut]
