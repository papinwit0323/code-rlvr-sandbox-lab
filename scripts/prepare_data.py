"""Prepare google-research-datasets/mbpp (sanitized) into train/eval JSONL with safe function-name hints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from code_rlvr.prompts import build_mbpp_prompt  # noqa: E402


def main() -> None:
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "sanitized")
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    for split in ("train", "validation"):
        for r in ds[split]:
            train_rows.append(
                {
                    "task_id": int(r["task_id"]),
                    "prompt": build_mbpp_prompt(r["prompt"], r["test_list"]),
                    "test_list": list(r["test_list"]),
                    "test_imports": list(r.get("test_imports") or []),
                }
            )
    eval_rows = []
    for r in ds["test"]:
        eval_rows.append(
            {
                "task_id": int(r["task_id"]),
                "prompt": build_mbpp_prompt(r["prompt"], r["test_list"]),
                "test_list": list(r["test_list"]),
                "test_imports": list(r.get("test_imports") or []),
            }
        )

    split_counts = {name: len(ds[name]) for name in ds.keys()}
    meta = {
        "dataset": "google-research-datasets/mbpp",
        "config": "sanitized",
        "source_splits": split_counts,
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
    }
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "eval.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in eval_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Source splits: {split_counts}")
    print(f"Saved {len(train_rows)} train tasks / {len(eval_rows)} held-out test tasks.")


if __name__ == "__main__":
    main()
