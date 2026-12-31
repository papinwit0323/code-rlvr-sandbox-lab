import math
import pytest

from code_rlvr.metrics import estimate_pass_at_k, mean_pass_at_k
from code_rlvr.prompts import build_mbpp_prompt, infer_function_name, parse_code_completion
from code_rlvr.sandbox import check_code_safety, run_unit_tests_sandboxed


def test_infer_function_name_and_prompt_no_answer_leak():
    tests = ["assert similar_elements((3, 4), (4, 5)) == (4,)", "assert similar_elements((1,), (2,)) == ()"]
    assert infer_function_name(tests) == "similar_elements"
    assert infer_function_name(["assert frozenset(my_fn(list(range(3)))) == frozenset([0])"]) == "my_fn"
    msgs = build_mbpp_prompt("Find shared elements.", tests)
    assert "similar_elements" in msgs[1]["content"]
    assert "(4,)" not in msgs[1]["content"]  # Must NOT leak test expected answers!


def test_parse_code_completion():
    ok = parse_code_completion("<think>Use set intersection.</think>\n<code_python>\n```python\ndef f(x):\n    return x\n```\n</code_python>")
    assert ok.format_ok is True and ok.code == "def f(x):\n    return x"
    dup = parse_code_completion("<code_python>a</code_python><code_python>b</code_python>")
    assert dup.duplicate_tags is True and dup.format_ok is False


def test_sandbox_all_partial_fail_timeout_and_security():
    good = "def add(a, b):\n    return a + b"
    res = run_unit_tests_sandboxed(good, ["assert add(1, 2) == 3", "assert add(0, 5) == 5"])
    assert res.status == "all_passed" and res.pass_rate == 1.0

    partial = "def add(a, b):\n    return 3"
    r2 = run_unit_tests_sandboxed(partial, ["assert add(1, 2) == 3", "assert add(0, 5) == 5"])
    assert r2.status == "partial_pass" and r2.passed_tests == 1 and r2.pass_rate == 0.5

    inf_loop = "def add(a, b):\n    while True:\n        pass"
    r3 = run_unit_tests_sandboxed(inf_loop, ["assert add(1, 2) == 3"], timeout_sec=0.3)
    assert r3.status == "timeout"

    for evil in ("import os\nos.system('echo hi')", "open('/etc/passwd')", "eval('1+1')", "from subprocess import run"):
        safe, reason = check_code_safety(evil)
        assert safe is False and reason is not None
        rr = run_unit_tests_sandboxed(evil, ["assert True"])
        assert rr.status == "forbidden_code"


def test_unbiased_pass_at_k():
    assert estimate_pass_at_k(5, 0, 1) == 0.0
    assert estimate_pass_at_k(5, 5, 1) == 1.0
    assert estimate_pass_at_k(5, 1, 1) == pytest.approx(0.2)
    assert estimate_pass_at_k(5, 1, 5) == 1.0
    assert math.isclose(mean_pass_at_k([5, 5], [1, 5], 1), 0.6)
