# Mini Transformer

A 7.3M-parameter, byte-level, decoder-only Transformer written from scratch in PyTorch and pretrained on TinyStories. It was built in five tested steps:

1. **Data pipeline**: byte-level tokenizer, document parsing and deduplication, document-level train/val/test split, unigram and bigram baselines
2. **Causal multi-head self-attention**, written by hand
3. **GPT model**: pre-LN blocks, GPT-2 initialization, weight tying, next-token loss
4. **Training loop**: AdamW, warmup + cosine schedule, gradient accumulation and clipping, bit-exact checkpoint resume
5. **Generation**: temperature / top-k sampling, plus a KV cache verified against full recomputation

165 unit tests cover all five steps.

## Results

Held-out loss on a document-level split (lower is better). One token is one byte, so bits/token equals bits/byte. The test split was evaluated once, after every model and training choice was fixed.

| Model | val nats/token | val bits/byte | test nats/token | test bits/byte |
|---|---:|---:|---:|---:|
| Uniform over 257 tokens | 5.549 | 8.006 | 5.549 | 8.006 |
| Unigram (add-1) | 3.062 | 4.417 | 3.061 | 4.417 |
| Bigram (add-1) | 2.285 | 3.296 | 2.284 | 3.296 |
| **GPT, 7.3M params** | **0.726** | **1.048** | **0.715** | **1.031** |

The Transformer cuts held-out loss by 68% (val) and 69% (test) relative to the bigram baseline. Train and val loss stay close throughout, so the model is not overfitting; val loss was still falling at the last step, so longer training should help.

![Training and validation loss](docs/loss_curve.png)

**Training setup.** 4 layers, 6 heads, d_model 384, context 256 bytes. AdamW (β = 0.9, 0.95; weight decay 0.1 on matrices only), learning rate warmed up over 100 steps to 1e-3, then cosine-decayed to 1e-4, gradient clipping at 1.0. Batches of 32 × 256 tokens for 2,000 steps: 16.4M tokens, about 0.83 epoch of the 19.9M-token training split. On a MacBook Pro GPU (Apple silicon, MPS) this ran at about 39k tokens/s and took roughly 7 minutes.

**Sample** (prompt "Once upon a time", temperature 0.8, top-k 40, cut at 200 bytes):

> Once upon a time, there was a little boy named Tim. Tim was a gifted and a big bus. He loved to play with his friends. One day, Tim saw a rabbit tree in the grass. He wanted to see what was inside.

The text is locally fluent, with real words and a story shape, but not always coherent, as expected from a model this small.

## KV cache

`scripts/benchmark_generation.py` generates 128 tokens greedily with and without the cache and checks that both produce identical tokens (they do in every run). Measured on the same MacBook Pro, on its CPU and its GPU (MPS), median of 3 runs:

| Device | Prompt | TPOT, no cache (ms) | TPOT, KV cache (ms) | tokens/s, no cache | tokens/s, KV cache | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 8 | 7.5 | 2.4 | 133 | 408 | 3.1× |
| CPU | 64 | 9.2 | 2.1 | 109 | 465 | 4.3× |
| CPU | 128 | 11.5 | 1.6 | 88 | 630 | 7.2× |
| GPU (MPS) | 8 | 10.2 | 10.1 | 98 | 99 | 1.0× |
| GPU (MPS) | 64 | 10.3 | 10.4 | 98 | 96 | 1.0× |
| GPU (MPS) | 128 | 12.1 | 10.1 | 83 | 99 | 1.2× |

TPOT is the average time per output token after the first. Time to first token (TTFT, 4–12 ms) is about the same with and without the cache, because prefill does the same work either way; the cache only changes the decode phase.

**On the CPU** the cache speeds decoding up 3.1–7.2×, and the gain grows with the prompt: without the cache every step recomputes the whole context, so TPOT climbs from 7.5 to 11.5 ms, while with the cache each step processes a single token.

**On the GPU** the cache gives almost nothing (1.0–1.2×). Every decode step takes about 10 ms whether it recomputes 8 tokens or 255. That suggests the step time is dominated by fixed per-step overhead, such as launching dozens of small GPU kernels and Python dispatch, rather than by arithmetic: recomputing the context was already nearly free, so there was little for the cache to save. With the cache, the CPU (408–630 tokens/s) decodes this small model faster than the GPU (about 99 tokens/s). The cache pays off where per-token compute dominates: larger models, longer contexts, or a CPU.

The KV cache costs 2 (k and v) × 4 layers × 384 dims × 4 bytes = 12 KB per token, or 3.1 MB for a full 256-token context.

## Design notes

- **No leakage between splits.** Documents are assigned to train/val/test by a SHA-256 hash of their normalized text, so the split does not depend on order, appending data never moves old documents, and near-duplicates always land in the same split. Deduplication runs before splitting.
- **Special tokens cannot be injected.** The end-of-text token (id 256) is inserted only by code; the string `<|endoftext|>` in the text encodes as ordinary bytes.
- **Comparable numbers.** Validation loss uses non-overlapping windows that score every target token exactly once, weighted by token count, the same targets the n-gram baselines score.
- **Bit-exact resume.** Checkpoints hold model weights, AdamW moments, the step, the best val loss and every RNG state (global and data sampler). A test kills training mid-run, resumes it, and checks that the final weights match an uninterrupted run bit for bit. Checkpoints are written atomically (temp file + `os.replace`) and loaded with `weights_only=True`.
- **KV cache correctness.** Feeding tokens one at a time through the cache reproduces the full forward pass's logits at every position (to within 1e-5), and greedy decoding with and without the cache produces identical tokens.

## Limitations

- Learned absolute position embeddings cap the context at 256 bytes, so cached generation stops at 256 positions.
- The model saw less than one epoch and was still improving.
- Generation runs one sequence at a time; there is no batched decoding with padding.

## Quick start

```
pip3 install torch
python3 -m unittest discover -s tests      # 165 tests
python3 scripts/prepare_data.py            # download TinyStories and build data/
python3 scripts/model_check.py             # parameter breakdown, initial loss, overfit one batch
python3 scripts/train.py --quick           # 200-step smoke test
python3 scripts/train.py                   # full training; add --resume to continue after Ctrl+C
python3 scripts/generate.py                # write a story with checkpoints/best.pt
python3 scripts/benchmark_generation.py    # TTFT / TPOT / tokens per second, with and without the KV cache
python3 scripts/evaluate_test.py           # one-time evaluation on the held-out test split
```

## Development

Code is formatted and linted with [ruff](https://docs.astral.sh/ruff/) (settings in `pyproject.toml`):

```
pip3 install ruff
ruff format . && ruff check .
```

## Layout

```
minigpt/data.py        byte tokenizer, parsing, dedup, document-level split, n-gram baselines
minigpt/attention.py   causal mask, scaled dot-product attention, multi-head self-attention
minigpt/model.py       MLP, pre-LN block, GPT with weight tying and GPT-2 init
minigpt/train.py       batching, LR schedule, optimizer groups, evaluation, checkpoints, training loop
minigpt/generate.py    sampling, generation, KV cache
scripts/               data prep, training, generation, benchmarking, final test evaluation
tests/                 one test file per step
pyproject.toml         project metadata and ruff settings
```

## Data and acknowledgements

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan & Li, 2023), licensed CDLA-Sharing-1.0. The dataset is not included in this repository; `scripts/prepare_data.py` downloads it into `data/`, which git ignores. This project uses the official validation file (27,630 stories) as its whole corpus and re-splits it 90/5/5.

The initialization and weight-tying conventions follow GPT-2, as popularized by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT).
