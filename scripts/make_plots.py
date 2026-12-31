from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from code_rlvr.plot import generate_code_plots  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=str, default="results")
    args = p.parse_args()
    for out in generate_code_plots(args.results_dir):
        print(f"Generated {out}")


if __name__ == "__main__":
    main()
