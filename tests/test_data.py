"""Tests for the byte tokenizer, document parsing, deduplication, splitting and n-gram baselines.

Run: python3 -m unittest tests.test_data -v
"""

import array
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from minigpt.data import (
    EOT_TEXT,
    ByteTokenizer,
    bigram_nll,
    deduplicate,
    normalize_for_dedup,
    parse_documents,
    split_documents,
    unigram_nll,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# ByteTokenizer
# ---------------------------------------------------------------------------
class TestByteTokenizer(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()

    def test_vocab(self):
        self.assertEqual(self.tok.vocab_size, 257)
        self.assertEqual(self.tok.eot_id, 256)

    def test_encode_ascii(self):
        self.assertEqual(self.tok.encode("hi"), [104, 105])
        self.assertEqual(self.tok.encode(""), [])

    def test_encode_multibyte_characters(self):
        self.assertEqual(self.tok.encode("é"), [195, 169])
        self.assertEqual(len(self.tok.encode("你好")), 6)
        self.assertEqual(len(self.tok.encode("🙂")), 4)

    def test_round_trip(self):
        for text in ["", "Once upon a time.", "line1\nline2\ttab", "Café 你好 🙂", " \x00 "]:
            with self.subTest(text=text):
                self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_special_token_text_cannot_become_eot(self):
        ids = self.tok.encode("before " + EOT_TEXT + " after")
        self.assertNotIn(256, ids)
        self.assertTrue(all(0 <= i < 256 for i in ids))

    def test_encode_rejects_bytes(self):
        with self.assertRaises(TypeError):
            self.tok.encode(b"hi")

    def test_decode_eot(self):
        self.assertEqual(self.tok.decode([104, 256, 105]), "h" + EOT_TEXT + "i")

    def test_decode_invalid_utf8_uses_replacement(self):
        self.assertEqual(self.tok.decode([0xFF]), "�")
        self.assertEqual(self.tok.decode([0xE4, 0xBD, 0xA0]), "你")
        # Bytes on either side of EOT decode separately; a split character is not rejoined.
        self.assertEqual(self.tok.decode([0xE4, 256, 0xBD]), "�" + EOT_TEXT + "�")

    def test_decode_rejects_out_of_range(self):
        for bad in ([257], [-1], [104, 1000]):
            with self.subTest(ids=bad), self.assertRaises(ValueError):
                self.tok.decode(bad)

    def test_encode_documents(self):
        self.assertEqual(self.tok.encode_documents(["ab", "c"]), [97, 98, 256, 99, 256])
        self.assertEqual(self.tok.encode_documents([]), [])
        ids = self.tok.encode_documents(["你", "好"])
        self.assertEqual(ids.count(256), 2)
        self.assertEqual(len(ids), 3 + 1 + 3 + 1)


# ---------------------------------------------------------------------------
# parse_documents / normalize_for_dedup / deduplicate
# ---------------------------------------------------------------------------
class TestParseDocuments(unittest.TestCase):
    def test_splits_and_strips(self):
        raw = "A\n<|endoftext|>\nB\nC\n<|endoftext|>\n"
        self.assertEqual(parse_documents(raw), ["A", "B\nC"])

    def test_keeps_inner_newlines(self):
        raw = "  Tom ran.\n\nHe was happy.  \n<|endoftext|>"
        self.assertEqual(parse_documents(raw), ["Tom ran.\n\nHe was happy."])

    def test_drops_empty_pieces(self):
        raw = "<|endoftext|>\n  \n<|endoftext|>A<|endoftext|><|endoftext|>"
        self.assertEqual(parse_documents(raw), ["A"])

    def test_no_separator_gives_one_document(self):
        self.assertEqual(parse_documents("just one story"), ["just one story"])
        self.assertEqual(parse_documents(""), [])

    def test_custom_separator(self):
        self.assertEqual(parse_documents("a###b###", separator="###"), ["a", "b"])

    def test_empty_separator_rejected(self):
        with self.assertRaises(ValueError):
            parse_documents("abc", separator="")


class TestDeduplicate(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_for_dedup("  Hello,\n  World! "), "hello world")
        self.assertEqual(normalize_for_dedup("Don't STOP"), "dont stop")
        self.assertEqual(normalize_for_dedup("Café 你好!"), "café 你好")
        self.assertEqual(normalize_for_dedup("!!!"), "")

    def test_exact_duplicates_keep_first(self):
        self.assertEqual(deduplicate(["a", "b", "a", "c", "b"]), (["a", "b", "c"], 2))

    def test_near_duplicates(self):
        docs = ["Tom ran home.", "tom  ran home", "TOM RAN HOME!", "Tom ran to home."]
        kept, removed = deduplicate(docs)
        self.assertEqual(kept, ["Tom ran home.", "Tom ran to home."])
        self.assertEqual(removed, 2)

    def test_keeps_original_text_and_order(self):
        kept, removed = deduplicate(["B story.", "A story.", "b STORY"])
        self.assertEqual(kept, ["B story.", "A story."])
        self.assertEqual(removed, 1)

    def test_empty(self):
        self.assertEqual(deduplicate([]), ([], 0))

    def test_accepts_any_iterable(self):
        self.assertEqual(deduplicate(iter(["x", "X"])), (["x"], 1))


# ---------------------------------------------------------------------------
# split_documents
# ---------------------------------------------------------------------------
def many_docs(n=10_000):
    return [f"Story number {i}: a cat named Kit found a red ball." for i in range(n)]


class TestSplitDocuments(unittest.TestCase):
    def test_every_document_in_exactly_one_split(self):
        docs = many_docs(2_000)
        s = split_documents(docs)
        self.assertEqual(set(s), {"train", "val", "test"})
        combined = s["train"] + s["val"] + s["test"]
        self.assertEqual(sorted(combined), sorted(docs))

    def test_fractions_roughly_respected(self):
        docs = many_docs()
        s = split_documents(docs, val_fraction=0.05, test_fraction=0.05)
        self.assertTrue(0.04 <= len(s["val"]) / len(docs) <= 0.06, len(s["val"]))
        self.assertTrue(0.04 <= len(s["test"]) / len(docs) <= 0.06, len(s["test"]))
        s2 = split_documents(docs, val_fraction=0.2, test_fraction=0.0)
        self.assertEqual(s2["test"], [])
        self.assertTrue(0.18 <= len(s2["val"]) / len(docs) <= 0.22, len(s2["val"]))

    def test_deterministic(self):
        docs = many_docs(1_000)
        self.assertEqual(split_documents(docs), split_documents(docs))

    def test_assignment_does_not_depend_on_position(self):
        docs = many_docs(1_000)
        shuffled = docs[:]
        random.Random(0).shuffle(shuffled)
        a, b = split_documents(docs), split_documents(shuffled)
        for name in ("train", "val", "test"):
            self.assertEqual(set(a[name]), set(b[name]), name)

    def test_assignment_does_not_depend_on_other_documents(self):
        docs = many_docs(1_000)
        full = split_documents(docs)
        half = split_documents(docs[:500])
        for name in ("train", "val", "test"):
            self.assertEqual(set(half[name]), set(full[name]) & set(docs[:500]), name)

    def test_keeps_input_order_within_each_split(self):
        docs = many_docs(1_000)
        position = {d: i for i, d in enumerate(docs)}
        for name, part in split_documents(docs).items():
            idx = [position[d] for d in part]
            self.assertEqual(idx, sorted(idx), name)

    def test_seed_changes_assignment(self):
        docs = many_docs(1_000)
        self.assertNotEqual(
            set(split_documents(docs, seed=1)["val"]), set(split_documents(docs, seed=2)["val"])
        )

    def test_near_duplicates_land_in_same_split(self):
        base = many_docs(300)
        variants = [d.upper() for d in base] + [d.replace(":", " ") for d in base]
        s = split_documents(base + variants)
        where = {d: name for name, part in s.items() for d in part}
        for i, d in enumerate(base):
            self.assertEqual(where[d], where[variants[i]])
            self.assertEqual(where[d], where[variants[300 + i]])

    def test_same_result_in_other_processes(self):
        # The built-in hash() would fail here: string hashing is salted per process.
        docs = many_docs(300)
        expected = split_documents(docs)
        code = (
            "import json, sys\n"
            "from minigpt.data import split_documents\n"
            "docs = json.loads(sys.stdin.read())\n"
            "print(json.dumps(split_documents(docs)))\n"
        )
        for hash_seed in ("0", "12345"):
            env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=str(ROOT))
            out = subprocess.run(
                [sys.executable, "-c", code],
                input=json.dumps(docs),
                capture_output=True,
                text=True,
                cwd=ROOT,
                env=env,
                check=True,
            )
            self.assertEqual(json.loads(out.stdout), expected, f"PYTHONHASHSEED={hash_seed}")

    def test_invalid_fractions(self):
        docs = many_docs(10)
        for val, test in ((-0.1, 0.05), (0.05, 1.0), (0.6, 0.4), (0.5, 0.7)):
            with self.subTest(val=val, test=test), self.assertRaises(ValueError):
                split_documents(docs, val_fraction=val, test_fraction=test)

    def test_empty_input(self):
        self.assertEqual(split_documents([]), {"train": [], "val": [], "test": []})


# ---------------------------------------------------------------------------
# n-gram baselines
# ---------------------------------------------------------------------------
class TestUnigram(unittest.TestCase):
    def test_hand_computed(self):
        # train=[0,0,1]，V=2，alpha=1：p(0)=3/5，p(1)=2/5
        # eval = [0, 1]: only the second token (1) is scored.
        self.assertAlmostEqual(unigram_nll([0, 0, 1], [0, 1], 2), -math.log(0.4))
        self.assertAlmostEqual(unigram_nll([0, 0, 1], [1, 0, 0], 2), -math.log(0.6))

    def test_first_eval_token_is_not_scored(self):
        self.assertAlmostEqual(unigram_nll([0, 0, 1], [1, 0], 2), unigram_nll([0, 0, 1], [0, 0], 2))

    def test_empty_train_is_uniform(self):
        self.assertAlmostEqual(unigram_nll([], [0, 1, 3], 4), math.log(4))

    def test_alpha(self):
        # alpha=0.5：p(1) = (1 + 0.5) / (3 + 0.5 * 2) = 0.375
        self.assertAlmostEqual(unigram_nll([0, 0, 1], [0, 1], 2, alpha=0.5), -math.log(0.375))

    def test_accepts_array_and_tuple(self):
        expected = unigram_nll([0, 0, 1], [0, 1], 2)
        self.assertAlmostEqual(unigram_nll(array.array("H", [0, 0, 1]), (0, 1), 2), expected)


class TestBigram(unittest.TestCase):
    def test_hand_computed(self):
        # Adjacent pairs in train = [0, 1, 0, 1, 0, 0]: (0,1) (1,0) (0,1) (1,0) (0,0).
        # Three pairs start with 0 (the final 0 has no successor): 0->1 twice, 0->0 once.
        # Two pairs start with 1: 1->0 twice.
        # eval=[0,1,1]：p(1|0)=(2+1)/(3+2)=0.6，p(1|1)=(0+1)/(2+2)=0.25
        expected = -(math.log(0.6) + math.log(0.25)) / 2
        self.assertAlmostEqual(bigram_nll([0, 1, 0, 1, 0, 0], [0, 1, 1], 2), expected)

    def test_unseen_context_is_uniform(self):
        # No training pair starts with 2, so p(. | 2) is uniform.
        self.assertAlmostEqual(bigram_nll([0, 1, 0, 1], [2, 0], 3), math.log(3))

    def test_beats_unigram_on_structured_text(self):
        train = [0, 1] * 500
        evaluation = [0, 1] * 50
        uni = unigram_nll(train, evaluation, 2)
        bi = bigram_nll(train, evaluation, 2)
        self.assertAlmostEqual(uni, math.log(2), places=2)
        self.assertLess(bi, 0.01)

    def test_huge_alpha_approaches_uniform(self):
        self.assertAlmostEqual(
            bigram_nll([0, 1] * 50, [0, 1, 0], 4, alpha=1e12), math.log(4), places=6
        )

    def test_accepts_array_and_tuple(self):
        expected = bigram_nll([0, 1, 0, 1, 0, 0], [0, 1, 1], 2)
        self.assertAlmostEqual(
            bigram_nll(array.array("H", [0, 1, 0, 1, 0, 0]), (0, 1, 1), 2), expected
        )


class TestNgramValidation(unittest.TestCase):
    def test_invalid_arguments(self):
        for fn in (unigram_nll, bigram_nll):
            cases = [
                dict(train_ids=[0, 1], eval_ids=[0], vocab_size=2),  # eval too short
                dict(train_ids=[0, 1], eval_ids=[0, 1], vocab_size=0),  # invalid vocab size
                dict(train_ids=[0, 1], eval_ids=[0, 1], vocab_size=2, alpha=0),
                dict(train_ids=[0, 1], eval_ids=[0, 1], vocab_size=2, alpha=float("inf")),
                dict(train_ids=[0, 5], eval_ids=[0, 1], vocab_size=2),  # out-of-range id in train
                dict(train_ids=[0, 1], eval_ids=[0, 2], vocab_size=2),  # out-of-range id in eval
                dict(train_ids=[0, 1], eval_ids=[-1, 0], vocab_size=2),  # negative id
            ]
            for kwargs in cases:
                with self.subTest(fn=fn.__name__, **{k: str(v) for k, v in kwargs.items()}):
                    with self.assertRaises(ValueError):
                        fn(**kwargs)


# ---------------------------------------------------------------------------
# End to end: scripts/prepare_data.py on local synthetic data (no network)
# ---------------------------------------------------------------------------
def fake_tinystories(n=600):
    names = ["Tom", "Lily", "Max", "Sue", "Ben", "Mia"]
    things = ["ball", "kite", "cake", "boat", "drum", "hat"]
    stories = []
    for i in range(n):
        name, thing = names[i % 6], things[(i // 6) % 6]
        stories.append(
            f"Once upon a time, there was a kid named {name}. "
            f"{name} had a {thing} with the number {i} on it.\n\n"
            f"{name} was very happy. The end."
        )
    stories += [stories[0], stories[1].upper()]  # one exact and one near duplicate
    return "\n<|endoftext|>\n".join(stories) + "\n<|endoftext|>\n", stories


class TestPrepareScript(unittest.TestCase):
    def test_end_to_end(self):
        raw, stories = fake_tinystories()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "raw.txt").write_text(raw, encoding="utf-8")
            out = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "prepare_data.py"),
                    "--input",
                    str(tmp / "raw.txt"),
                    "--out",
                    str(tmp / "data"),
                ],
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)

            meta = json.loads((tmp / "data" / "meta.json").read_text())
            self.assertEqual(meta["documents_parsed"], 602)
            self.assertEqual(meta["duplicates_removed"], 2)
            self.assertEqual(sum(meta["documents"].values()), 600)
            self.assertEqual(meta["vocab_size"], 257)
            self.assertEqual(meta["eot_id"], 256)
            total = sum(len(s.encode("utf-8")) + 1 for s in stories[:600])
            self.assertEqual(sum(meta["tokens"].values()), total)

            for name in ("train", "val", "test"):
                arr = array.array("H")
                path = tmp / "data" / f"{name}.bin"
                arr.frombytes(path.read_bytes())
                if sys.byteorder != "little":
                    arr.byteswap()
                self.assertEqual(len(arr), meta["tokens"][name])
                self.assertEqual(arr[-1], 256)
                self.assertEqual(arr.count(256), meta["documents"][name])

            base = meta["baselines_val_nats_per_token"]
            self.assertAlmostEqual(base["uniform"], math.log(257))
            self.assertLess(base["bigram"], base["unigram"])
            self.assertLess(base["unigram"], base["uniform"])


if __name__ == "__main__":
    unittest.main()
