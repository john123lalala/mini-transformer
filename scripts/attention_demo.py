#!/usr/bin/env python3
"""Walk one tiny batch through MultiHeadSelfAttention and print every tensor shape.

Run from the project root after step 2's tests pass:

    python3 scripts/attention_demo.py

It uses a random (untrained) layer on the 5 bytes of "hello", so the attention weights
are not meaningful yet. The point is the shapes and the causal pattern.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minigpt.attention import MultiHeadSelfAttention, attention, causal_mask  # noqa: E402


def main() -> None:
    torch.manual_seed(0)
    text = "hello"
    ids = torch.tensor([list(text.encode("utf-8"))])  # (B=1, T=5)
    B, T = ids.shape
    C, H = 8, 2
    D = C // H

    embed = nn.Embedding(257, C)
    layer = MultiHeadSelfAttention(C, H).eval()

    x = embed(ids)
    print(f"token ids             {tuple(ids.shape)}  {ids.tolist()[0]}")
    print(f"x = embed(ids)        {tuple(x.shape)}   (B, T, C)")

    with torch.no_grad():
        qkv = layer.qkv(x)
        print(f"qkv(x)                {tuple(qkv.shape)}  (B, T, 3C)")
        q, k, v = qkv.split(C, dim=-1)
        print(f"q, k, v               {tuple(q.shape)}   each (B, T, C)")
        q, k, v = (t.view(B, T, H, D).transpose(1, 2) for t in (q, k, v))
        print(f"split into heads      {tuple(q.shape)} (B, H, T, D)")
        scores = q @ k.transpose(-2, -1)
        print(f"q @ k^T               {tuple(scores.shape)} (B, H, T, T)")
        mask = causal_mask(T, T)
        out, w = attention(q, k, v, mask)
        print(f"attention output      {tuple(out.shape)} (B, H, T, D)")
        merged = out.transpose(1, 2).contiguous().view(B, T, C)
        print(f"merge heads           {tuple(merged.shape)}   (B, T, C)")
        final = layer.proj(merged)
        print(f"proj                  {tuple(final.shape)}   (B, T, C)")

        same = torch.allclose(final, layer(x), atol=1e-6)
        print(f"\nstep-by-step result equals layer(x): {same}")

    labels = list(text)
    print("\nattention weights, head 0 (row = query, column = key; upper triangle must be 0):")
    print("      " + "".join(f"{c:>7s}" for c in labels))
    for i, row in enumerate(w[0, 0].tolist()):
        print(f"  {labels[i]:>3s} " + "".join(f"{p:7.3f}" for p in row))


if __name__ == "__main__":
    main()
