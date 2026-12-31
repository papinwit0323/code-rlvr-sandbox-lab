"""AST-guarded subprocess Python unit-test sandbox for safe RLVR code verification.

Why NOT just run `exec(code)` inside the training process?
1. RL policies will eventually emit infinite loops (`while True: pass`) or `sys.exit(0)`
   — crashing your entire Colab A100 training job!
2. Arbitrary imports (`os`, `subprocess`, `socket`, `shutil`) or `open()` could corrupt
   checkpoints or leak tokens from the environment!

Defenses here:
  1. AST static guard rejects forbidden imports (`os`, `sys`, `subprocess`, `socket`,
     `urllib`, `requests`, `shutil`, `pathlib`, `ctypes`, `pickle`, `importlib`, etc.)
     and forbidden builtins (`open`, `eval`, `exec`, `compile`, `__import__`, `input`, `exit`, `quit`).
  2. Fresh isolated subprocess (`python -I -S` with stripped env) executes each test
     independently with a hard wall-clock `timeout_sec` (default 2.0s).
  3. Returns exact **graded pass count** (`passed_tests / total_tests`) for denser RL rewards!
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import time
from dataclasses import dataclass

FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "urllib",
        "http",
        "requests",
        "pathlib",
        "ctypes",
        "multiprocessing",
        "threading",
        "signal",
        "pickle",
        "importlib",
        "tempfile",
        "glob",
        "builtins",
    }
)
FORBIDDEN_CALLS = frozenset({"open", "eval", "exec", "compile", "__import__", "input", "exit", "quit", "breakpoint"})


@dataclass(frozen=True)
class SandboxResult:
    status: str  # "all_passed" | "partial_pass" | "failed" | "syntax_error" | "timeout" | "forbidden_code" | "no_code"
    passed_tests: int
    total_tests: int
    pass_rate: float
    elapsed_ms: float
    error: str | None = None


def check_code_safety(code: str) -> tuple[bool, str | None]:
    """Static AST pre-check rejecting syntax errors, forbidden imports, and dangerous builtins."""
    if not isinstance(code, str) or not code.strip():
        return False, "no_code"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"forbidden_call:{node.func.id}"
    return True, None


_RUNNER_SCRIPT = r"""
import json, sys
payload = json.loads(sys.stdin.read())
code = payload["code"]
test_imports = payload.get("test_imports", [])
tests = payload["tests"]

ns = {}
try:
    for imp in test_imports:
        exec(imp, ns)
    exec(code, ns)
except Exception as exc:
    print(json.dumps({"passed": 0, "total": len(tests), "error": f"{type(exc).__name__}: {exc}"}))
    sys.exit(0)

passed = 0
last_err = None
for t in tests:
    try:
        exec(t, ns)
        passed += 1
    except Exception as exc:
        last_err = f"{type(exc).__name__}: {exc}"
print(json.dumps({"passed": passed, "total": len(tests), "error": last_err}))
"""


def run_unit_tests_sandboxed(
    code: str,
    tests: list[str],
    test_imports: list[str] | None = None,
    timeout_sec: float = 2.0,
) -> SandboxResult:
    """Execute candidate Python code against unit tests inside an isolated subprocess."""
    t0 = time.perf_counter()
    if not isinstance(code, str) or not code.strip():
        return SandboxResult("no_code", 0, len(tests), 0.0, 0.0, "empty code")

    safe, err = check_code_safety(code)
    if not safe:
        elapsed = (time.perf_counter() - t0) * 1000.0
        status = "syntax_error" if (err and err.startswith("syntax_error")) else "forbidden_code"
        return SandboxResult(status, 0, len(tests), 0.0, round(elapsed, 2), err)

    payload = json.dumps({"code": code, "test_imports": list(test_imports or []), "tests": tests})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _RUNNER_SCRIPT],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            env={},  # Strip all secrets/env vars (HF_TOKEN, GH_TOKEN, etc.)!
        )
    except subprocess.TimeoutExpired:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return SandboxResult("timeout", 0, len(tests), 0.0, round(elapsed, 2), "timeout")

    elapsed = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0 or not proc.stdout.strip():
        return SandboxResult("failed", 0, len(tests), 0.0, round(elapsed, 2), proc.stderr.strip()[:200] or "crash")

    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        passed = int(data["passed"])
        total = max(int(data["total"]), 1)
        rate = passed / total
        if passed == total:
            status = "all_passed"
        elif passed > 0:
            status = "partial_pass"
        else:
            status = "failed"
        return SandboxResult(status, passed, total, round(rate, 4), round(elapsed, 2), data.get("error"))
    except Exception as exc:
        return SandboxResult("failed", 0, len(tests), 0.0, round(elapsed, 2), str(exc))
