#!/usr/bin/env python3
"""Download TinyStories and build byte-level train/val/test token files.

Run from the project root after step 1's tests pass:

    python3 scripts/prepare_data.py                    # download + build everything
    python3 scripts/prepare_data.py --max-docs 2000    # quick run on a subset
    python3 scripts/prepare_data.py --input FILE       # use a file you downloaded yourself

Outputs (in data/ by default, which is git-ignored):
    train.bin / val.bin / test.bin   uint16 little-endian token ids, EOT (256) after each story
    meta.json                        source, license, counts, split settings, val baselines
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minigpt.data import (  # noqa: E402
    ByteTokenizer,
    bigram_nll,
    deduplicate,
    parse_documents,
    split_documents,
    unigram_nll,
)

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
SOURCES = ["TinyStoriesV2-GPT4-valid.txt", "TinyStories-valid.txt"]
LICENSE = "CDLA-Sharing-1.0 (https://huggingface.co/datasets/roneneldan/TinyStories)"
CITATION = "Eldan & Li, 2023. TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"


def log(msg: str) -> None:
    print(msg, flush=True)


def download(raw_dir: Path) -> tuple[Path, str]:
    """Download the first available source file into raw_dir (skips if already there)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        target = raw_dir / name
        url = BASE_URL + name
        if target.exists():
            log(f"Using cached {target}")
            return target, url
    errors = []
    for name in SOURCES:
        target = raw_dir / name
        url = BASE_URL + name
        partial = target.with_suffix(target.suffix + ".part")
        log(f"Downloading {url}")
        try:
            last = [0.0]

            def hook(blocks, block_size, total, last=last):
                now = time.time()
                if now - last[0] > 1 and total > 0:
                    last[0] = now
                    done = min(blocks * block_size, total)
                    log(f"  {done / 1e6:6.1f} / {total / 1e6:.1f} MB")

            urllib.request.urlretrieve(url, partial, reporthook=hook)
            partial.replace(target)  # only a complete file gets the final name
            return target, url
        except (urllib.error.URLError, OSError) as exc:
            errors.append(f"{name}: {exc}")
            partial.unlink(missing_ok=True)
    hint = (
        "Download failed:\n  " + "\n  ".join(errors) + "\n\n"
        "If the error mentions CERTIFICATE_VERIFY_FAILED (common with the python.org installer on macOS),\n"
        "run 'Install Certificates.command' in your Applications/Python 3.x folder, or download manually:\n"
        f"  mkdir -p {raw_dir}\n"
        f"  curl -L -o {raw_dir / SOURCES[0]} {BASE_URL + SOURCES[0]}\n"
        f"  python3 scripts/prepare_data.py --input {raw_dir / SOURCES[0]}"
    )
    raise SystemExit(hint)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_tokens(ids: list[int], path: Path) -> None:
    arr = array.array("H", ids)
    if arr.itemsize != 2:
        raise SystemExit("array('H') is not 2 bytes on this platform")
    if sys.byteorder != "little":
        arr.byteswap()
    with open(path, "wb") as f:
        arr.tofile(f)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", type=Path, help="local TinyStories .txt file (skip download)")
    p.add_argument(
        "--out", type=Path, default=ROOT / "data", help="output directory (default: data/)"
    )
    p.add_argument(
        "--max-docs", type=int, default=0, help="keep only the first N parsed documents (0 = all)"
    )
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--test-fraction", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args(argv)

    t0 = time.time()
    if args.input:
        raw_path, url = args.input, None
        if not raw_path.exists():
            raise SystemExit(f"--input file not found: {raw_path}")
    else:
        raw_path, url = download(args.out / "raw")

    raw = raw_path.read_text(encoding="utf-8", errors="replace")
    docs = parse_documents(raw)
    parsed = len(docs)
    if args.max_docs:
        docs = docs[: args.max_docs]
    log(
        f"Parsed {parsed:,} documents from {raw_path.name} ({len(raw) / 1e6:.1f} M characters)"
        + (f"; keeping the first {len(docs):,}" if args.max_docs else "")
    )

    kept, removed = deduplicate(docs)
    log(f"Removed {removed:,} duplicate / near-duplicate documents; {len(kept):,} remain")

    splits = split_documents(kept, args.val_fraction, args.test_fraction, args.seed)
    for name in ("train", "val", "test"):
        if not splits[name]:
            raise SystemExit(
                f"The {name} split is empty ({len(kept)} documents in total). "
                "Use more documents, or check that the file separates stories with <|endoftext|>."
            )

    tok = ByteTokenizer()
    ids = {name: tok.encode_documents(part) for name, part in splits.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, seq in ids.items():
        write_tokens(seq, args.out / f"{name}.bin")
        log(
            f"  {name:5s}: {len(splits[name]):7,} docs  {len(seq):12,} tokens  -> {args.out / (name + '.bin')}"
        )

    log("Computing baselines on val (test is held out until the final evaluation) ...")
    t1 = time.time()
    baselines = {
        "uniform": math.log(tok.vocab_size),
        "unigram": unigram_nll(ids["train"], ids["val"], tok.vocab_size),
        "bigram": bigram_nll(ids["train"], ids["val"], tok.vocab_size),
    }
    log(f"  done in {time.time() - t1:.1f}s")
    log("  model     nats/token  bits/token  perplexity")
    for name, nll in baselines.items():
        log(f"  {name:8s}  {nll:10.4f}  {nll / math.log(2):10.4f}  {math.exp(nll):10.2f}")

    meta = {
        "source_file": raw_path.name,
        "source_url": url,
        "license": LICENSE,
        "citation": CITATION,
        "raw_sha256": sha256_file(raw_path),
        "documents_parsed": parsed,
        "max_docs": args.max_docs or None,
        "duplicates_removed": removed,
        "documents": {name: len(part) for name, part in splits.items()},
        "tokens": {name: len(seq) for name, seq in ids.items()},
        "vocab_size": tok.vocab_size,
        "eot_id": tok.eot_id,
        "dtype": "uint16",
        "byteorder": "little",
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "test_fraction": args.test_fraction,
        "baselines_val_nats_per_token": baselines,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (args.out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    sample = splits["val"][0]
    log("\nFirst val story (first 200 characters):")
    log("  " + sample[:200].replace("\n", "\n  "))
    log(f"Its first 12 token ids: {tok.encode(sample)[:12]}")
    log(f"\nWrote {args.out / 'meta.json'}  (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
