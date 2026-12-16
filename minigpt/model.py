"""Decoder-only GPT: pre-LN Transformer blocks with a next-token loss.

Shape notation: B = batch, T = sequence length, C = d_model, V = vocabulary size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt.attention import MultiHeadSelfAttention


@dataclass
class GPTConfig:
    """Model hyperparameters. The defaults give about 7.3M parameters."""

    vocab_size: int = 257  # 256 byte values + EOT
    block_size: int = 256  # maximum context length (number of position embeddings)
    n_layer: int = 4
    n_head: int = 6
    d_model: int = 384
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self):
        for name in ("vocab_size", "block_size", "n_layer", "n_head", "d_model"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


def shift_for_next_token(seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a ``(B, T + 1)`` batch into inputs ``seq[:, :-1]`` and targets ``seq[:, 1:]``."""
    if seq.dim() != 2 or seq.size(1) < 2:
        raise ValueError(f"seq must have shape (B, T + 1) with T + 1 >= 2, got {tuple(seq.shape)}")
    return seq[:, :-1], seq[:, 1:]


class MLP(nn.Module):
    """Feed-forward network: C -> 4C -> GELU -> C -> dropout."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(config.d_model, 4 * config.d_model, bias=config.bias)
        self.act = nn.GELU()
        self.proj = nn.Linear(4 * config.d_model, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(self.act(self.fc(x))))


class Block(nn.Module):
    """Pre-LN Transformer block: ``x + attn(ln1(x))``, then ``x + mlp(ln2(x))``."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = MultiHeadSelfAttention(
            config.d_model, config.n_head, config.dropout, config.bias
        )
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    """Token + learned position embeddings, ``n_layer`` blocks, final LayerNorm, LM head.

    The LM head shares its weight matrix with the token embedding. Initialization
    follows GPT-2: weights ~ N(0, 0.02^2), biases zero, and the two residual
    projections per block (``attn.proj`` and ``mlp.proj``) scaled down to
    N(0, (0.02 / sqrt(2 * n_layer))^2) so the residual stream does not grow with depth.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.block_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * config.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        """Total parameter count; the tied embedding is counted once."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute logits ``(B, T, V)`` and, if ``targets`` is given, the mean cross-entropy.

        Target positions equal to -100 are ignored in the loss.

        Raises:
            ValueError: if ``idx`` is not 2-D, is longer than ``block_size``, or
                ``targets`` has a different shape.
        """
        if idx.dim() != 2:
            raise ValueError(f"idx must have shape (B, T), got {tuple(idx.shape)}")
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.config.block_size}")

        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, C)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))  # (B, T, V)

        loss = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match idx {tuple(idx.shape)}"
                )
            loss = F.cross_entropy(
                logits.reshape(B * T, -1), targets.reshape(B * T), ignore_index=-100
            )
        return logits, loss
