"""Text generation: sampling, plain generation and KV-cache generation.

``forward_with_cache`` reuses the model's own submodules and the attention
functions from ``minigpt.attention``; ``causal_mask(q_len, k_len)`` with
``q_len < k_len`` covers the case of new queries attending to cached keys.
"""

from __future__ import annotations

import torch

from minigpt.attention import attention, causal_mask
from minigpt.model import GPT


def sample_next(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Pick the next token from ``(B, V)`` logits; returns a ``(B,)`` long tensor.

    ``temperature == 0`` is greedy (argmax). Otherwise logits are divided by the
    temperature, optionally restricted to the ``top_k`` largest, and sampled with
    ``generator``. Sampling happens on the generator's device.
    """
    if logits.dim() != 2:
        raise ValueError(f"logits must have shape (B, V), got {tuple(logits.shape)}")
    if temperature < 0:
        raise ValueError("temperature must not be negative")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if generator is not None and probs.device.type != generator.device.type:
        sample = torch.multinomial(probs.cpu(), 1, generator=generator)
        return sample.squeeze(-1).to(logits.device)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def _check_stop(idx: torch.Tensor, stop_token: int | None) -> None:
    if stop_token is not None and idx.size(0) != 1:
        raise ValueError("stop_token is only supported for batch size 1")


@torch.no_grad()
def generate(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
    stop_token: int | None = None,
) -> torch.Tensor:
    """Generate without a cache, re-running the model on the full context each step.

    The context is cropped to the last ``block_size`` tokens. Generation stops early
    after ``stop_token`` (batch size 1 only). Returns ``(B, T + generated)``.
    """
    _check_stop(idx, stop_token)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            window = idx[:, -model.config.block_size :]
            logits, _ = model(window)
            nxt = sample_next(logits[:, -1], temperature, top_k, generator)
            idx = torch.cat([idx, nxt.unsqueeze(1)], dim=1)
            if stop_token is not None and nxt.item() == stop_token:
                break
        return idx
    finally:
        model.train(was_training)


class KVCache:
    """Per-layer keys and values, each ``(B, H, cached_length, D)``."""

    def __init__(self, n_layer: int):
        self.layers: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_layer

    @property
    def length(self) -> int:
        """Number of cached positions (0 when empty)."""
        first = self.layers[0]
        return 0 if first is None else first[0].size(2)

    def append(
        self, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new keys and values to ``layer`` and return the full cached tensors."""
        if self.layers[layer] is not None:
            old_k, old_v = self.layers[layer]
            k = torch.cat([old_k, k], dim=2)
            v = torch.cat([old_v, v], dim=2)
        self.layers[layer] = (k, v)
        return k, v

    def nbytes(self) -> int:
        """Total memory held by the cache, in bytes."""
        return sum(t.numel() * t.element_size() for kv in self.layers if kv is not None for t in kv)


def _cached_attention(attn, x: torch.Tensor, cache: KVCache, layer: int) -> torch.Tensor:
    B, T, C = x.shape
    H, D = attn.n_heads, attn.head_dim
    q, k, v = attn.qkv(x).split(C, dim=-1)
    q = q.view(B, T, H, D).transpose(1, 2)
    k = k.view(B, T, H, D).transpose(1, 2)
    v = v.view(B, T, H, D).transpose(1, 2)
    k_all, v_all = cache.append(layer, k, v)
    mask = causal_mask(T, k_all.size(2), device=x.device)
    out, _ = attention(q, k_all, v_all, mask)
    out = out.transpose(1, 2).contiguous().view(B, T, C)
    return attn.proj(out)


@torch.no_grad()
def forward_with_cache(model: GPT, idx: torch.Tensor, cache: KVCache) -> torch.Tensor:
    """Run ``(B, T_new)`` new tokens through the model, extending ``cache``.

    New tokens occupy positions ``cache.length .. cache.length + T_new - 1``. Returns
    logits ``(B, T_new, V)`` that match a full forward pass over the whole sequence.

    Raises:
        ValueError: if the cached plus new length exceeds ``block_size``.
    """
    B, T = idx.shape
    start = cache.length
    if start + T > model.config.block_size:
        raise ValueError(
            f"cached {start} + new {T} tokens exceed block_size {model.config.block_size}"
        )
    pos = torch.arange(start, start + T, device=idx.device)
    x = model.tok_emb(idx) + model.pos_emb(pos)
    for i, block in enumerate(model.blocks):
        x = x + _cached_attention(block.attn, block.ln1(x), cache, i)
        x = x + block.mlp(block.ln2(x))
    return model.lm_head(model.ln_f(x))


@torch.no_grad()
def generate_cached(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
    stop_token: int | None = None,
) -> torch.Tensor:
    """Generate with a KV cache: one prefill pass, then one token per decode step.

    The model processes ``T + max_new_tokens - 1`` tokens in total. Because position
    embeddings are learned and absolute, ``T + max_new_tokens - 1`` must not exceed
    ``block_size``. Greedy output is identical to ``generate``.
    """
    _check_stop(idx, stop_token)
    B, T = idx.shape
    if max_new_tokens <= 0:
        return idx
    if T + max_new_tokens - 1 > model.config.block_size:
        raise ValueError(
            f"prompt {T} + {max_new_tokens} new tokens - 1 exceeds block_size "
            f"{model.config.block_size}; absolute position embeddings cannot go further"
        )
    was_training = model.training
    model.eval()
    try:
        cache = KVCache(len(model.blocks))
        logits = forward_with_cache(model, idx, cache)[:, -1]  # prefill
        out = [idx]
        for i in range(max_new_tokens):
            nxt = sample_next(logits, temperature, top_k, generator)
            out.append(nxt.unsqueeze(1))
            if i == max_new_tokens - 1 or (stop_token is not None and nxt.item() == stop_token):
                break
            # decode: only the newest token goes through the model
            logits = forward_with_cache(model, nxt.unsqueeze(1), cache)[:, -1]
        return torch.cat(out, dim=1)
    finally:
        model.train(was_training)
