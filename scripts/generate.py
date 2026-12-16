#!/usr/bin/env python3
"""Write a story with the trained model.

Run from the project root after step 5's tests pass (and after training in step 4):

    python3 scripts/generate.py
    python3 scripts/generate.py --prompt "Once upon a time, a little dog" --temperature 0.8 --top-k 40
    python3 scripts/generate.py --num-samples 3 --seed 7
    python3 scripts/generate.py --no-cache         # same output, slower

Generation stops at the end-of-story token or after --max-new-tokens bytes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minigpt.data import ByteTokenizer  # noqa: E402
from minigpt.generate import generate, generate_cached  # noqa: E402
from minigpt.model import GPT, GPTConfig  # noqa: E402
from minigpt.train import pick_device  # noqa: E402


def load_model(path: Path, device: str) -> GPT:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    print(f"Loaded {path} (step {state['step']}, val loss {state['best_val']:.4f})")
    return model.to(device).eval()


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.pt")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--no-cache", action="store_true", help="use generate() instead of generate_cached()"
    )
    args = p.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"{args.checkpoint} not found. Train first: python3 scripts/train.py")
    device = pick_device(args.device)
    model = load_model(args.checkpoint, device)
    tok = ByteTokenizer()
    idx = torch.tensor([tok.encode(args.prompt)], device=device)

    limit = model.config.block_size - idx.size(1) + 1
    n_new = args.max_new_tokens
    if not args.no_cache and n_new > limit:
        print(
            f"(KV cache can only go up to block_size; generating {limit} tokens instead of {n_new})"
        )
        n_new = limit
    fn = generate if args.no_cache else generate_cached
    g = torch.Generator().manual_seed(args.seed)

    for i in range(args.num_samples):
        t0 = time.time()
        out = fn(
            model,
            idx,
            n_new,
            temperature=args.temperature,
            top_k=args.top_k,
            generator=g,
            stop_token=tok.eot_id,
        )
        elapsed = time.time() - t0
        new = out.size(1) - idx.size(1)
        text = tok.decode(out[0].tolist()).replace("<|endoftext|>", "")
        print(
            f"\n--- sample {i + 1} ({new} tokens, {elapsed:.2f}s, {new / elapsed:,.0f} tok/s, "
            f"{'no cache' if args.no_cache else 'KV cache'}) ---"
        )
        print(text)


if __name__ == "__main__":
    main()
