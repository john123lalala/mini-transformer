#!/usr/bin/env python3
"""Final, one-time evaluation on the held-out TEST split.

Run from the project root once, after training is finished and you will not change the
model or its settings any more:

    python3 scripts/evaluate_test.py

It evaluates checkpoints/best.pt on the whole data/test.bin, computes the same n-gram
baselines on test (trained on train), and stores everything under "test" in
checkpoints/summary.json. Running it again is refused unless you pass --again: every
extra look at test makes it a little less of an unseen test set.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minigpt.data import bigram_nll, unigram_nll  # noqa: E402
from minigpt.model import GPT, GPTConfig  # noqa: E402
from minigpt.train import evaluate, load_tokens, pick_device  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.pt")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--again", action="store_true", help="evaluate even if a test result already exists"
    )
    args = p.parse_args()

    summary_path = args.checkpoint.parent / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if "test" in summary and not args.again:
        raise SystemExit(
            f"{summary_path} already has a test result: {summary['test']}\n"
            "Test is meant to be looked at once. Pass --again if you really need to re-run it."
        )
    if not args.checkpoint.exists():
        raise SystemExit(f"{args.checkpoint} not found. Train first: python3 scripts/train.py")

    device = pick_device(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    model = model.to(device)
    block_size = model.config.block_size

    test = load_tokens(args.data_dir / "test.bin")
    print(f"Evaluating {args.checkpoint} (step {state['step']}) on {len(test):,} test tokens ...")
    gpt = evaluate(model, test, block_size, 32, device)

    print("Computing n-gram baselines on test (pure Python, may take a few seconds) ...")
    train_ids = load_tokens(args.data_dir / "train.bin").tolist()
    test_ids = test.tolist()
    rows = {
        "uniform": math.log(257),
        "unigram": unigram_nll(train_ids, test_ids, 257),
        "bigram": bigram_nll(train_ids, test_ids, 257),
        "GPT (best.pt)": gpt,
    }
    print("\nTEST set")
    print("  model            nats/token  bits/token  perplexity")
    for name, v in rows.items():
        print(f"  {name:15s}  {v:10.4f}  {v / math.log(2):10.4f}  {math.exp(v):10.2f}")

    summary["test"] = {
        "checkpoint_step": state["step"],
        "test_tokens": len(test),
        "nats_per_token": rows,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {summary_path}")


if __name__ == "__main__":
    main()
