"""第 1 步：数据管线。

把 TinyStories 原始文本变成模型能吃的 token 序列，并算出两个最简单的基线。
只用 Python 标准库。写完后在项目根目录运行：
    python3 -m unittest tests.test_data -v

建议的完成顺序：
    ByteTokenizer → parse_documents → normalize_for_dedup → deduplicate
    → split_documents → unigram_nll → bigram_nll

每个函数要做什么都写在 docstring 里。把 `raise NotImplementedError` 换成你的实现。
"""
from __future__ import annotations

import hashlib  # split_documents 会用到
import math     # n-gram 基线会用到
from typing import Iterable, Sequence

EOT_TEXT = "<|endoftext|>"


# ---------------------------------------------------------------------------
# 字节级 tokenizer
# ---------------------------------------------------------------------------
class ByteTokenizer:
    vocab_size = 257
    eot_id = 256

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"encode 需要 str，收到 {type(text).__name__}")
        return list(text.encode("utf-8"))

    def decode(self, ids: Iterable[int]) -> str:
        parts: list[str] = []
        buf = bytearray()
        for i in ids:
            if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < self.vocab_size:
                raise ValueError(f"token id {i!r} 不在 0..{self.vocab_size - 1} 范围内")
            if i == self.eot_id:
                parts.append(buf.decode("utf-8", errors="replace"))
                parts.append(EOT_TEXT)
                buf.clear()
            else:
                buf.append(i)
        parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def encode_documents(self, docs: Iterable[str]) -> list[int]:
        out: list[int] = []
        for doc in docs:
            out.extend(self.encode(doc))
            out.append(self.eot_id)
        return out


# ---------------------------------------------------------------------------
# 文档解析与去重
# ---------------------------------------------------------------------------
def parse_documents(raw_text: str, separator: str = EOT_TEXT) -> list[str]:
    if not separator:
        raise ValueError("separator 不能为空")
    docs = []
    for piece in raw_text.split(separator):
        piece = piece.strip()
        if piece:
            docs.append(piece)
    return docs


def normalize_for_dedup(text: str) -> str:
    kept = "".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace())
    return " ".join(kept.split())


def deduplicate(docs: Iterable[str]) -> tuple[list[str], int]:
    seen: set[str] = set()
    kept: list[str] = []
    removed = 0
    for doc in docs:
        key = normalize_for_dedup(doc)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        kept.append(doc)
    return kept, removed


# ---------------------------------------------------------------------------
# 按文档划分 train / val / test
# ---------------------------------------------------------------------------
def _unit_interval(seed: int, key: str) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_documents(
    docs: Sequence[str],
    val_fraction: float = 0.05,
    test_fraction: float = 0.05,
    seed: int = 1337,
) -> dict[str, list[str]]:
    for name, frac in (("val_fraction", val_fraction), ("test_fraction", test_fraction)):
        if not 0 <= frac < 1:
            raise ValueError(f"{name} 必须在 [0, 1) 之间，收到 {frac}")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction 必须小于 1，否则训练集为空")

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for doc in docs:
        u = _unit_interval(seed, normalize_for_dedup(doc))
        if u < test_fraction:
            splits["test"].append(doc)
        elif u < test_fraction + val_fraction:
            splits["val"].append(doc)
        else:
            splits["train"].append(doc)
    return splits


# ---------------------------------------------------------------------------
# n-gram 基线
# ---------------------------------------------------------------------------
def _check_args(vocab_size: int, alpha: float, eval_ids: Sequence[int]) -> None:
    if not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError(f"vocab_size 必须是正整数，收到 {vocab_size!r}")
    if not (alpha > 0 and math.isfinite(alpha)):
        raise ValueError(f"alpha 必须是有限的正数，收到 {alpha!r}")
    if len(eval_ids) < 2:
        raise ValueError("eval_ids 至少要有 2 个 token（第 1 个只作为上下文，不打分）")


def _check_id(t: int, vocab_size: int) -> None:
    if not 0 <= t < vocab_size:
        raise ValueError(f"token id {t} 不在 0..{vocab_size - 1} 范围内")


def unigram_nll(
    train_ids: Sequence[int],
    eval_ids: Sequence[int],
    vocab_size: int,
    alpha: float = 1.0,
) -> float:
    _check_args(vocab_size, alpha, eval_ids)
    counts = [0] * vocab_size
    for t in train_ids:
        _check_id(t, vocab_size)
        counts[t] += 1
    denom = len(train_ids) + alpha * vocab_size

    total = 0.0
    for t in eval_ids[1:]:
        _check_id(t, vocab_size)
        total -= math.log((counts[t] + alpha) / denom)
    _check_id(eval_ids[0], vocab_size)
    return total / (len(eval_ids) - 1)


def bigram_nll(
    train_ids: Sequence[int],
    eval_ids: Sequence[int],
    vocab_size: int,
    alpha: float = 1.0,
) -> float:
    _check_args(vocab_size, alpha, eval_ids)
    counts = [[0] * vocab_size for _ in range(vocab_size)]
    row_totals = [0] * vocab_size
    prev = None
    for t in train_ids:
        _check_id(t, vocab_size)
        if prev is not None:
            counts[prev][t] += 1
            row_totals[prev] += 1
        prev = t

    total = 0.0
    prev = eval_ids[0]
    _check_id(prev, vocab_size)
    for t in eval_ids[1:]:
        _check_id(t, vocab_size)
        p = (counts[prev][t] + alpha) / (row_totals[prev] + alpha * vocab_size)
        total -= math.log(p)
        prev = t
    return total / (len(eval_ids) - 1)
