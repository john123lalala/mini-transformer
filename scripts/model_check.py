#!/usr/bin/env python3
"""Sanity-check the GPT model before real training.

Run from the project root after step 3's tests pass:

    python3 scripts/model_check.py

It prints where the parameters are, checks the loss of the untrained model against
ln(257), then trains on ONE fixed batch for a few dozen steps. The loss should drop
fast (the model memorizes the batch); this proves the forward pass, loss and
backward pass are wired up, and gives a first throughput number on your device.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minigpt.model import GPT, GPTConfig, shift_for_next_token  # noqa: E402


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def load_batch(batch_size: int, seq_len: int, seed: int) -> tuple[torch.Tensor, str]:
    """B windows of seq_len + 1 tokens from data/val.bin, or random bytes if it is missing."""
    g = torch.Generator().manual_seed(seed)
    path = ROOT / "data" / "val.bin"
    if not path.exists():
        return torch.randint(
            0, 256, (batch_size, seq_len + 1), generator=g
        ), "random bytes (data/val.bin not found)"
    arr = array.array("H")
    arr.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        arr.byteswap()
    data = torch.tensor(arr, dtype=torch.long)
    starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=g)
    return torch.stack([data[s : s + seq_len + 1] for s in starts.tolist()]), "data/val.bin"


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--device", default=pick_device())
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    torch.manual_seed(0)
    config = GPTConfig()
    model = GPT(config).to(args.device)

    # ---- where the parameters are -------------------------------------------------
    print(f"Config: {config}")
    print(f"Device: {args.device}\n")
    C = config.d_model
    block = model.blocks[0]
    rows = [
        ("tok_emb (shared with lm_head)", model.tok_emb.weight.numel()),
        ("pos_emb", model.pos_emb.weight.numel()),
        (
            f"attention  x {config.n_layer} layers",
            sum(p.numel() for p in block.attn.parameters()) * config.n_layer,
        ),
        (
            f"MLP        x {config.n_layer} layers",
            sum(p.numel() for p in block.mlp.parameters()) * config.n_layer,
        ),
        (
            f"LayerNorms x {config.n_layer} layers + ln_f",
            (block.ln1.weight.numel() * 2 + block.ln2.weight.numel() * 2) * config.n_layer + 2 * C,
        ),
    ]
    for name, n in rows:
        print(f"  {name:32s} {n:>10,}")
    total = model.num_params()
    print(f"  {'total (num_params)':32s} {total:>10,}")
    if sum(n for _, n in rows) != total:
        print("  (rows do not add up to num_params: check weight tying and bias settings)")

    # ---- loss of the untrained model ---------------------------------------------
    seq, source = load_batch(args.batch_size, args.seq_len, seed=0)
    x, y = (t.to(args.device) for t in shift_for_next_token(seq))
    model.eval()
    with torch.no_grad():
        _, loss = model(x, y)
    print(f"\nBatch: {tuple(x.shape)} from {source}")
    print(f"Untrained loss: {loss.item():.4f}   ln(257) = {math.log(257):.4f}")
    meta_path = ROOT / "data" / "meta.json"
    if meta_path.exists():
        base = json.loads(meta_path.read_text())["baselines_val_nats_per_token"]
        print(
            f"Val baselines from step 1: unigram {base['unigram']:.4f}, bigram {base['bigram']:.4f}"
        )

    # ---- overfit this one batch ----------------------------------------------------
    print(f"\nTraining on this single batch for {args.steps} steps (AdamW, lr {args.lr}):")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sync(args.device)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"  step {step:4d}  loss {loss.item():.4f}")
    sync(args.device)
    elapsed = time.time() - t0
    tokens = args.steps * x.numel()
    print(
        f"\n{tokens:,} tokens in {elapsed:.1f}s  ->  {tokens / elapsed:,.0f} tokens/s on {args.device}"
    )
    print("The loss should end far below the bigram baseline: the model is memorizing this batch,")
    print("which only shows the wiring is right. Real learning is measured on val in step 4.")


if __name__ == "__main__":
    main()
