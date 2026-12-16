"""Data pipeline: byte-level tokenization, document handling and n-gram baselines.

Turns raw TinyStories text into token sequences and provides the two simplest
reference models (unigram and bigram) that the Transformer is compared against.
Standard library only.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence

EOT_TEXT = "<|endoftext|>"


# ---------------------------------------------------------------------------
# Byte-level tokenizer
# ---------------------------------------------------------------------------
class ByteTokenizer:
    """One token per UTF-8 byte, plus an end-of-text token.

    The vocabulary has 257 entries: ids 0-255 are byte values and id 256 is EOT.
    EOT is only ever inserted by ``encode_documents``; the literal string
    ``"<|endoftext|>"`` inside text encodes as ordinary bytes, so it cannot be
    used to inject a document boundary.
    """

    vocab_size = 257
    eot_id = 256

    def encode(self, text: str) -> list[int]:
        """Encode a string as its UTF-8 bytes. Never produces ``eot_id``."""
        if not isinstance(text, str):
            raise TypeError(f"encode expects str, got {type(text).__name__}")
        return list(text.encode("utf-8"))

    def decode(self, ids: Iterable[int]) -> str:
        """Decode token ids back to text.

        Invalid UTF-8 sequences become U+FFFD instead of raising, because generated
        bytes are not guaranteed to be valid UTF-8. EOT is rendered as
        ``"<|endoftext|>"``, and the bytes on either side of it are decoded separately.

        Raises:
            ValueError: if any id is outside ``0 .. vocab_size - 1``.
        """
        parts: list[str] = []
        buf = bytearray()
        for i in ids:
            if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < self.vocab_size:
                raise ValueError(f"token id {i!r} is outside 0..{self.vocab_size - 1}")
            if i == self.eot_id:
                parts.append(buf.decode("utf-8", errors="replace"))
                parts.append(EOT_TEXT)
                buf.clear()
            else:
                buf.append(i)
        parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def encode_documents(self, docs: Iterable[str]) -> list[int]:
        """Concatenate documents into one token stream, each followed by EOT."""
        out: list[int] = []
        for doc in docs:
            out.extend(self.encode(doc))
            out.append(self.eot_id)
        return out


# ---------------------------------------------------------------------------
# Parsing and deduplication
# ---------------------------------------------------------------------------
def parse_documents(raw_text: str, separator: str = EOT_TEXT) -> list[str]:
    """Split a raw file into documents.

    Each document is stripped of surrounding whitespace (inner newlines are kept),
    and empty pieces are dropped.

    Raises:
        ValueError: if ``separator`` is empty.
    """
    if not separator:
        raise ValueError("separator must not be empty")
    docs = []
    for piece in raw_text.split(separator):
        piece = piece.strip()
        if piece:
            docs.append(piece)
    return docs


def normalize_for_dedup(text: str) -> str:
    """Normalize text for duplicate detection.

    Lowercases, drops every character that is neither alphanumeric nor whitespace,
    and collapses whitespace runs into single spaces.
    """
    kept = "".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace())
    return " ".join(kept.split())


def deduplicate(docs: Iterable[str]) -> tuple[list[str], int]:
    """Remove exact and near duplicates, keeping the first occurrence in order.

    Two documents are duplicates when their ``normalize_for_dedup`` forms match.

    Returns:
        The kept documents (original text) and the number removed.
    """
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
# Document-level train / val / test split
# ---------------------------------------------------------------------------
def _unit_interval(seed: int, key: str) -> float:
    """Map (seed, key) to a stable number in [0, 1) using SHA-256."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_documents(
    docs: Sequence[str],
    val_fraction: float = 0.05,
    test_fraction: float = 0.05,
    seed: int = 1337,
) -> dict[str, list[str]]:
    """Assign whole documents to train, val and test.

    The split of a document depends only on its normalized text and the seed: it is
    independent of order and of the other documents, stable across processes
    (unlike the salted built-in ``hash``), and near-duplicates always share a split.
    Input order is preserved within each split. Small inputs may leave a split empty.

    Raises:
        ValueError: if a fraction is outside [0, 1) or the two sum to 1 or more.
    """
    for name, frac in (("val_fraction", val_fraction), ("test_fraction", test_fraction)):
        if not 0 <= frac < 1:
            raise ValueError(f"{name} must be in [0, 1), got {frac}")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be below 1, or train would be empty")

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
# n-gram baselines
#
# Both functions return the mean negative log-likelihood per token in nats. Only
# eval_ids[1:] are scored (eval_ids[0] is context only), matching the Transformer's
# next-token targets so the numbers are directly comparable. Add-alpha smoothing
# keeps every probability above zero.
# ---------------------------------------------------------------------------
def _check_args(vocab_size: int, alpha: float, eval_ids: Sequence[int]) -> None:
    if not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError(f"vocab_size must be a positive integer, got {vocab_size!r}")
    if not (alpha > 0 and math.isfinite(alpha)):
        raise ValueError(f"alpha must be a finite positive number, got {alpha!r}")
    if len(eval_ids) < 2:
        raise ValueError("eval_ids needs at least 2 tokens (the first is context only)")


def _check_id(t: int, vocab_size: int) -> None:
    if not 0 <= t < vocab_size:
        raise ValueError(f"token id {t} is outside 0..{vocab_size - 1}")


def unigram_nll(
    train_ids: Sequence[int],
    eval_ids: Sequence[int],
    vocab_size: int,
    alpha: float = 1.0,
) -> float:
    """Context-free baseline: p(t) = (count(t) + alpha) / (N + alpha * V)."""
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
    """Previous-token baseline: p(b | a) = (count(a, b) + alpha) / (count(a, .) + alpha * V).

    ``count(a, .)`` counts adjacent pairs starting with ``a``, so the final training
    token, which has no successor, does not contribute.
    """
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
