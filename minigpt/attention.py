"""第 2 步：多头因果自注意力。

亲手写出 Transformer 最核心的一层。需要 PyTorch。写完后在项目根目录运行：
    python3 -m unittest tests.test_attention -v

建议的完成顺序：causal_mask → attention → MultiHeadSelfAttention

规则：attention 必须自己用矩阵乘法和 softmax 算，不许调用
torch.nn.functional.scaled_dot_product_attention 或 nn.MultiheadAttention
（测试会检查）。可以用 torch.softmax、torch.tril、masked_fill 这些基础操作。

形状记号：B = batch 大小，T = 序列长度，C = d_model，H = 头数，D = C // H（每个头的维度）。
"""
from __future__ import annotations

import math  # attention 会用到

import torch
import torch.nn as nn


def causal_mask(q_len: int, k_len: int, device: torch.device | str | None = None) -> torch.Tensor:
    if q_len <= 0 or k_len <= 0:
        raise ValueError(f"长度必须为正，收到 q_len={q_len}, k_len={k_len}")
    if q_len > k_len:
        raise ValueError(f"q_len ({q_len}) 不能大于 k_len ({k_len})")
    ones = torch.ones(q_len, k_len, dtype=torch.bool, device=device)
    return torch.tril(ones, diagonal=k_len - q_len)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.size(-1) != k.size(-1):
        raise ValueError(f"q 和 k 的最后一维必须相同：{q.size(-1)} vs {k.size(-1)}")
    if k.size(-2) != v.size(-2):
        raise ValueError(f"k 和 v 的长度必须相同：{k.size(-2)} vs {v.size(-2)}")

    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))  # (..., Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    used = dropout(weights) if dropout is not None else weights
    return used @ v, weights


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) 必须能被 n_heads ({n_heads}) 整除")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.proj = nn.Linear(d_model, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        if x.dim() != 3 or x.size(-1) != self.d_model:
            raise ValueError(f"x 的形状应为 (B, T, {self.d_model})，收到 {tuple(x.shape)}")
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim

        q, k, v = self.qkv(x).split(C, dim=-1)        # 各 (B, T, C)
        q = q.view(B, T, H, D).transpose(1, 2)         # (B, H, T, D)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        mask = causal_mask(T, T, device=x.device)      # (T, T)，广播到 (B, H, T, T)
        out, weights = attention(q, k, v, mask, self.attn_dropout)  # (B, H, T, D)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.proj(out))
        return (out, weights) if return_weights else out
