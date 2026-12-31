"""MBPP prompt builder (injects ONLY expected function name — zero test leakage!) & parser."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Reason briefly inside <think>...</think> tags, "
    "then output ONE self-contained Python solution inside <code_python>...</code_python> tags "
    "(or a clean ```python ... ``` block inside <code_python>). Use the exact required function name."
)

_THINK_RE = re.compile(r"<think\s*>(.*?)</think\s*>", re.IGNORECASE | re.DOTALL)
_CODE_RE = re.compile(r"<code_python\s*>(.*?)</code_python\s*>", re.IGNORECASE | re.DOTALL)
_OPEN_CODE_RE = re.compile(r"<code_python\s*>", re.IGNORECASE)
_CLOSE_CODE_RE = re.compile(r"</code_python\s*>", re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think\s*>", re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</think\s*>", re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*```(?:python|py)?\s*\r?\n(.*?)\r?\n```\s*$", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class ParsedCodeCompletion:
    has_think: bool
    has_code: bool
    duplicate_tags: bool
    has_trailing_junk: bool
    format_ok: bool
    think: str
    code: str


_BUILTIN_SKIP = frozenset(
    {
        "set", "frozenset", "list", "tuple", "dict", "sorted", "reversed",
        "len", "abs", "round", "int", "float", "str", "bool", "complex",
        "all", "any", "sum", "min", "max", "range", "zip", "enumerate",
        "map", "filter", "pow", "divmod", "chr", "ord", "bin", "hex", "oct",
        "isinstance", "issubclass", "type", "next", "iter",
    }
)


def infer_function_name(test_list: list[str]) -> str | None:
    """Safely extract the target function name from MBPP's first assertion via AST (no test answers leaked!)."""
    for test in test_list:
        try:
            tree = ast.parse(test)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id not in _BUILTIN_SKIP:
                    return node.func.id
    return None


def build_mbpp_prompt(description: str, test_list: list[str]) -> list[dict[str, str]]:
    """Build chat messages for MBPP task including expected function name (without leaking expected outputs!)."""
    fn_name = infer_function_name(test_list)
    hint = f"\n\nRequired function name: `{fn_name}`" if fn_name else ""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Write a Python function to solve the following task:\n\n{description.strip()}{hint}"},
    ]


def strip_python_fence(text: str) -> str:
    m = _FENCE_RE.match(text.strip())
    return m.group(1).strip() if m else text.strip()


def parse_code_completion(text: str) -> ParsedCodeCompletion:
    if not isinstance(text, str) or not text:
        return ParsedCodeCompletion(False, False, False, False, False, "", "")
    dup = (
        len(_OPEN_THINK_RE.findall(text)) > 1
        or len(_CLOSE_THINK_RE.findall(text)) > 1
        or len(_OPEN_CODE_RE.findall(text)) > 1
        or len(_CLOSE_CODE_RE.findall(text)) > 1
    )
    if dup:
        return ParsedCodeCompletion(False, False, True, False, False, "", "")
    tm = _THINK_RE.search(text) if (len(_OPEN_THINK_RE.findall(text)) == 1 and len(_CLOSE_THINK_RE.findall(text)) == 1) else None
    cm = _CODE_RE.search(text) if (len(_OPEN_CODE_RE.findall(text)) == 1 and len(_CLOSE_CODE_RE.findall(text)) == 1) else None
    think = tm.group(1).strip() if tm else ""
    code = strip_python_fence(cm.group(1)) if cm else ""
    has_think = bool(think)
    has_code = bool(code)
    trailing = bool(text[cm.end() :].strip()) if cm else False
    in_order = bool(tm and cm and tm.end() <= cm.start())
    leading = bool(text[: tm.start()].strip()) if tm else False
    between = bool(text[tm.end() : cm.start()].strip()) if in_order else False
    return ParsedCodeCompletion(
        has_think=has_think,
        has_code=has_code,
        duplicate_tags=False,
        has_trailing_junk=trailing,
        format_ok=has_think and has_code and in_order and not leading and not between and not trailing,
        think=think,
        code=code,
    )
