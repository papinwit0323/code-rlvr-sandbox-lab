import ast
import inspect
import json
from pathlib import Path

from code_rlvr.config import load_config
from code_rlvr.eval import run_eval
from code_rlvr.plot import generate_code_plots
from code_rlvr.rewards import format_reward_func, syntax_reward_func, unit_test_reward_func
from code_rlvr.train import build_grpo_kwargs, run_training

ROOT = Path(__file__).resolve().parent.parent
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_rewards_and_grpo_kwargs():
    good = "<think>Add inputs.</think>\n<code_python>\ndef add(a, b):\n    return a + b\n</code_python>"
    assert format_reward_func([good]) == [0.25]
    assert syntax_reward_func([good]) == [0.25]
    assert unit_test_reward_func([good], test_list=[["assert add(1, 2) == 3", "assert add(2, 2) == 4"]]) == [2.0]

    gspo_cfg = load_config(ROOT / "configs" / "gspo.yaml")
    gspo = build_grpo_kwargs(gspo_cfg)
    assert gspo["importance_sampling_level"] == "sequence"
    assert gspo["epsilon"] == 3e-4 and gspo["epsilon_high"] == 4e-4
    assert gspo["vllm_mode"] == "colocate"
    assert "generation_batch_size" not in gspo

    # Newer TRL signature compatibility: drops max_prompt_length & converts warmup_ratio -> warmup_steps
    modern_params = frozenset({
        "output_dir", "learning_rate", "warmup_steps", "loss_type",
        "importance_sampling_level", "scale_rewards", "beta", "epsilon",
        "epsilon_high", "num_generations", "num_iterations",
        "steps_per_generation", "gradient_accumulation_steps", "use_vllm",
    })
    modern = build_grpo_kwargs(gspo_cfg, supported_params=modern_params)
    assert "max_prompt_length" not in modern
    assert "warmup_ratio" not in modern and modern["warmup_steps"] == gspo_cfg.warmup_ratio
    assert "vllm_mode" not in modern and modern["use_vllm"] is True


def test_unsloth_first_in_lazy_imports():
    for fn in (run_training, run_eval):
        tree = ast.parse(inspect.getsource(fn))
        nodes = sorted(
            (n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))),
            key=lambda n: (n.lineno, n.col_offset),
        )
        ml = [
            (n.module if isinstance(n, ast.ImportFrom) and n.module else n.names[0].name).split(".")[0]
            for n in nodes
        ]
        ml = [m for m in ml if m in {"unsloth", "torch", "datasets", "transformers", "trl"}]
        assert ml and ml[0] == "unsloth"


def test_plots_and_notebook_valid(tmp_path):
    for run, p1, p5 in (("base", 0.58, 0.72), ("grpo", 0.65, 0.79), ("gspo", 0.69, 0.82)):
        d = tmp_path / run
        d.mkdir()
        (d / "eval.json").write_text(json.dumps({"pass@1": p1, "pass@5": p5}), encoding="utf-8")
        if run != "base":
            (d / "metrics.jsonl").write_text(
                json.dumps({"step": 5, "unit_test_reward": p1}) + "\n"
                + json.dumps({"step": 10, "unit_test_reward": p5}) + "\n",
                encoding="utf-8",
            )
    created = generate_code_plots(tmp_path)
    assert {p.name for p in created} == {"unit_test_rewards.png", "pass_at_k.png"}
    for p in created:
        assert p.read_bytes().startswith(PNG_MAGIC)

    nb = json.loads((ROOT / "notebooks" / "colab_a100_code_rlvr.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    first_code = next(c for c in nb["cells"] if c["cell_type"] == "code")
    first_src = "".join(first_code["source"])
    assert first_src.index("pip install") < first_src.index("import torch")
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = [
            (l[: len(l) - len(l.lstrip())] + "pass") if l.lstrip().startswith(("!", "%")) else l
            for l in "".join(cell["source"]).splitlines()
        ]
        ast.parse("\n".join(lines), filename=f"cell_{idx}.py")
