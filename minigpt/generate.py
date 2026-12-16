"""第 5 步：文本生成 + KV cache。"""
from __future__ import annotations

import torch

from minigpt.attention import causal_mask, attention
from minigpt.model import GPT


def sample_next(logits, temperature=1.0, top_k=None, generator=None):
    if logits.dim() != 2:
        raise ValueError(f"logits 的形状应为 (B, V)，收到 {tuple(logits.shape)}")
    if temperature < 0:
        raise ValueError("temperature 不能为负")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k 必须为正整数")
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if generator is not None and probs.device.type != generator.device.type:
        return torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(-1).to(logits.device)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def _check_stop(idx, stop_token):
    if stop_token is not None and idx.size(0) != 1:
        raise ValueError("stop_token 只支持 batch 大小为 1")


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None, stop_token=None):
    _check_stop(idx, stop_token)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            window = idx[:, -model.config.block_size:]
            logits, _ = model(window)
            nxt = sample_next(logits[:, -1], temperature, top_k, generator)
            idx = torch.cat([idx, nxt.unsqueeze(1)], dim=1)
            if stop_token is not None and nxt.item() == stop_token:
                break
        return idx
    finally:
        model.train(was_training)


class KVCache:
    def __init__(self, n_layer):
        self.layers = [None] * n_layer

    @property
    def length(self):
        first = self.layers[0]
        return 0 if first is None else first[0].size(2)

    def append(self, layer, k, v):
        if self.layers[layer] is not None:
            old_k, old_v = self.layers[layer]
            k = torch.cat([old_k, k], dim=2)
            v = torch.cat([old_v, v], dim=2)
        self.layers[layer] = (k, v)
        return k, v

    def nbytes(self):
        return sum(t.numel() * t.element_size() for kv in self.layers if kv is not None for t in kv)


def _cached_attention(attn, x, cache, layer):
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
def forward_with_cache(model, idx, cache):
    B, T = idx.shape
    start = cache.length
    if start + T > model.config.block_size:
        raise ValueError(f"缓存 {start} + 新输入 {T} 超过了 block_size {model.config.block_size}")
    pos = torch.arange(start, start + T, device=idx.device)
    x = model.tok_emb(idx) + model.pos_emb(pos)
    for i, block in enumerate(model.blocks):
        x = x + _cached_attention(block.attn, block.ln1(x), cache, i)
        x = x + block.mlp(block.ln2(x))
    return model.lm_head(model.ln_f(x))


@torch.no_grad()
def generate_cached(model, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None, stop_token=None):
    _check_stop(idx, stop_token)
    B, T = idx.shape
    if max_new_tokens <= 0:
        return idx
    if T + max_new_tokens - 1 > model.config.block_size:
        raise ValueError(
            f"提示 {T} + 生成 {max_new_tokens} - 1 超过了 block_size {model.config.block_size}；"
            "绝对位置嵌入没法再往后排了"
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
            logits = forward_with_cache(model, nxt.unsqueeze(1), cache)[:, -1]  # decode：每次只算 1 个 token
        return torch.cat(out, dim=1)
    finally:
        model.train(was_training)
