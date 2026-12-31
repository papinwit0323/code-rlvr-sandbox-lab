from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from code_rlvr.eval import run_eval  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--n-samples", type=int, default=5)
    p.add_argument("--eval-data", type=str, default="data/eval.jsonl")
    args = p.parse_args()
    s = run_eval(
        run_name=args.run_name,
        adapter_path=args.adapter_path,
        eval_data_path=args.eval_data,
        num_samples_per_task=args.n_samples,
    )
    n_samples = s["n_samples"]
    pass_k = s[f"pass@{n_samples}"]
    print(f"[{s['run_name']}] pass@1={s['pass@1']*100:.2f}% | pass@{n_samples}={pass_k*100:.2f}%")


if __name__ == "__main__":
    main()
