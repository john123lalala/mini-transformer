#!/usr/bin/env python3
"""Measure how much the KV cache speeds up generation.

Run from the project root after step 5's tests pass:

    python3 scripts/benchmark_generation.py
    python3 scripts/benchmark_generation.py --device cpu

For several prompt lengths it generates the same number of tokens greedily, with and
without the cache, and reports:
    TTFT   time to first token = prefill (process the prompt) + pick the first token
    TPOT   time per output token after the first (the decode phase), averaged
    tok/s  generated tokens / total time
    KV     memory held by the KV cache at the end

Speed does not depend on the weights, so it uses checkpoints/best.pt when it exists and
a randomly initialized model of the same size otherwise. Results go to
checkpoints/generation_benchmark_<device>.json, so runs on different devices do not overwrite each other.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minigpt.generate import KVCache, forward_with_cache, sample_next  # noqa: E402
from minigpt.model import GPT, GPTConfig  # noqa: E402
from minigpt.train import pick_device, sync  # noqa: E402


@torch.no_grad()
def run_uncached(model, idx, n_new, device):
    block = model.config.block_size
    sync(device)
    t0 = time.perf_counter()
    nxt = sample_next(model(idx)[0][:, -1], temperature=0)
    sync(device)
    ttft = time.perf_counter() - t0
    seq = torch.cat([idx, nxt.unsqueeze(1)], dim=1)
    for _ in range(n_new - 1):
        nxt = sample_next(model(seq[:, -block:])[0][:, -1], temperature=0)
        seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
    sync(device)
    return ttft, time.perf_counter() - t0, None, seq


@torch.no_grad()
def run_cached(model, idx, n_new, device):
    cache = KVCache(len(model.blocks))
    sync(device)
    t0 = time.perf_counter()
    nxt = sample_next(forward_with_cache(model, idx, cache)[:, -1], temperature=0)
    sync(device)
    ttft = time.perf_counter() - t0
    out = [idx, nxt.unsqueeze(1)]
    for _ in range(n_new - 1):
        nxt = sample_next(forward_with_cache(model, nxt.unsqueeze(1), cache)[:, -1], temperature=0)
        out.append(nxt.unsqueeze(1))
    sync(device)
    return ttft, time.perf_counter() - t0, cache.nbytes(), torch.cat(out, dim=1)


def measure(fn, model, idx, n_new, device, repeats):
    fn(model, idx, n_new, device)  # warm-up (the first GPU call compiles kernels)
    runs = [fn(model, idx, n_new, device) for _ in range(repeats)]
    ttft = statistics.median(r[0] for r in runs)
    total = statistics.median(r[1] for r in runs)
    return {
        "ttft_ms": ttft * 1e3,
        "tpot_ms": (total - ttft) / (n_new - 1) * 1e3,
        "tokens_per_sec": n_new / total,
        "kv_bytes": runs[-1][2],
        "output": runs[-1][3],
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--prompt-lengths", type=int, nargs="+", default=[8, 64, 128])
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    device = pick_device(args.device)
    if args.checkpoint.exists():
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = GPT(GPTConfig(**state["model_config"]))
        model.load_state_dict(state["model"])
        source = str(args.checkpoint)
    else:
        torch.manual_seed(0)
        model = GPT(GPTConfig())
        source = "random init (no checkpoint found)"
    model = model.to(device).eval()
    cfg = model.config
    print(f"Model: {source}, {model.num_params():,} params, block_size {cfg.block_size}")
    print(f"Device: {device}, greedy decoding, median of {args.repeats} runs\n")

    header = f"{'prompt':>6} {'new':>4}  {'mode':8s} {'TTFT ms':>8} {'TPOT ms':>8} {'tok/s':>8} {'KV cache':>10}"
    print(header)
    print("-" * len(header))
    results = []
    g = torch.Generator().manual_seed(0)
    for T in args.prompt_lengths:
        n_new = min(args.new_tokens, cfg.block_size - T + 1)
        if n_new < 2:
            print(f"skip prompt length {T}: no room left under block_size {cfg.block_size}")
            continue
        idx = torch.randint(0, 256, (1, T), generator=g).to(device)
        plain = measure(run_uncached, model, idx, n_new, device, args.repeats)
        cached = measure(run_cached, model, idx, n_new, device, args.repeats)
        same = torch.equal(plain.pop("output").cpu(), cached.pop("output").cpu())
        for mode, r in (("no cache", plain), ("KV cache", cached)):
            kv = f"{r['kv_bytes'] / 1e6:.2f} MB" if r["kv_bytes"] else "-"
            print(
                f"{T:>6} {n_new:>4}  {mode:8s} {r['ttft_ms']:8.2f} {r['tpot_ms']:8.2f} "
                f"{r['tokens_per_sec']:8.0f} {kv:>10}"
            )
        speedup = cached["tokens_per_sec"] / plain["tokens_per_sec"]
        print(f"{'':>12}speedup {speedup:.2f}x, identical output: {same}")
        results.append(
            {
                "prompt_len": T,
                "new_tokens": n_new,
                "no_cache": plain,
                "kv_cache": cached,
                "speedup": speedup,
                "identical_output": same,
            }
        )

    per_token = 2 * cfg.n_layer * cfg.d_model * 4
    print(
        f"\nKV cache size per sequence = 2 (k, v) x {cfg.n_layer} layers x {cfg.d_model} dims x 4 bytes "
        f"= {per_token / 1024:.0f} KB per token, {per_token * cfg.block_size / 1e6:.1f} MB at {cfg.block_size} tokens"
    )

    out = ROOT / "checkpoints" / f"generation_benchmark_{device}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps({"device": device, "model": source, "results": results}, indent=2) + "\n"
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
