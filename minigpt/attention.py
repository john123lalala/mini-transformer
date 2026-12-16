"""Causal multi-head self-attention, written with plain matrix operations.

Shape notation: B = batch, T = sequence length, C = d_model, H = number of heads,
D = C // H (head dimension).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def causal_mask(q_len: int, k_len: int, device: torch.device | str | None = None) -> torch.Tensor:
    """Boolean ``(q_len, k_len)`` mask where True means "may attend".

    Queries are right-aligned with keys: query ``i`` sits at absolute position
    ``i + (k_len - q_len)`` and may attend to every key at or before it. With
    ``q_len == k_len`` this is the usual lower-triangular mask; ``q_len < k_len`` is
    the KV-cache case, where earlier keys are already cached.

    Raises:
        ValueError: if a length is not positive or ``q_len > k_len``.
    """
    if q_len <= 0 or k_len <= 0:
        raise ValueError(f"lengths must be positive, got q_len={q_len}, k_len={k_len}")
    if q_len > k_len:
        raise ValueError(f"q_len ({q_len}) must not exceed k_len ({k_len})")
    ones = torch.ones(q_len, k_len, dtype=torch.bool, device=device)
    return torch.tril(ones, diagonal=k_len - q_len)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled dot-product attention.

    Args:
        q: ``(..., Tq, D)`` queries.
        k: ``(..., Tk, D)`` keys.
        v: ``(..., Tk, D)`` values.
        mask: boolean mask broadcastable to ``(..., Tq, Tk)``; True means "may attend".
        dropout: optional module applied to the weights before they multiply ``v``.

    Returns:
        The output ``(..., Tq, D)`` and the attention weights ``(..., Tq, Tk)``
        before dropout.
    """
    if q.size(-1) != k.size(-1):
        raise ValueError(f"q and k must share the last dimension: {q.size(-1)} vs {k.size(-1)}")
    if k.size(-2) != v.size(-2):
        raise ValueError(f"k and v must have the same length: {k.size(-2)} vs {v.size(-2)}")

    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))  # (..., Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    used = dropout(weights) if dropout is not None else weights
    return used @ v, weights


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention: ``(B, T, C) -> (B, T, C)``.

    A single fused linear layer produces q, k and v; heads are split by reshaping
    to ``(B, T, H, D)`` and transposing to ``(B, H, T, D)``.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.proj = nn.Linear(d_model, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        """Apply attention; with ``return_weights`` also return ``(B, H, T, T)`` weights."""
        if x.dim() != 3 or x.size(-1) != self.d_model:
            raise ValueError(f"x must have shape (B, T, {self.d_model}), got {tuple(x.shape)}")
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim

        q, k, v = self.qkv(x).split(C, dim=-1)  # each (B, T, C)
        q = q.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        mask = causal_mask(T, T, device=x.device)  # (T, T), broadcast to (B, H, T, T)
        out, weights = attention(q, k, v, mask, self.attn_dropout)  # (B, H, T, D)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.proj(out))
        return (out, weights) if return_weights else out
