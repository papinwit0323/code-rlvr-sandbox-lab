from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from code_rlvr.config import load_config, validate_config  # noqa: E402
from code_rlvr.train import run_training  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--no-fast-inference", action="store_true")
    p.add_argument("--override-max-steps", type=int, default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.no_fast_inference:
        cfg.fast_inference = False
    if args.override_max_steps is not None:
        cfg.max_steps = args.override_max_steps
    validate_config(cfg)
    print(f"Saved adapter to {run_training(cfg)}")


if __name__ == "__main__":
    main()
