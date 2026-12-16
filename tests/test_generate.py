"""Tests for sampling, generation and the KV cache.

Run: python3 -m unittest tests.test_generate -v
"""

import unittest

import torch

from minigpt.generate import KVCache, forward_with_cache, generate, generate_cached, sample_next
from minigpt.model import GPT, GPTConfig

TINY = dict(vocab_size=257, block_size=32, n_layer=2, n_head=4, d_model=64)


def tiny_model(seed=0, **overrides):
    torch.manual_seed(seed)
    return GPT(GPTConfig(**{**TINY, **overrides})).eval()


def prompt(B=2, T=5, seed=1):
    return torch.randint(0, 257, (B, T), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------------------
# sample_next
# ---------------------------------------------------------------------------
class TestSampleNext(unittest.TestCase):
    def setUp(self):
        self.logits = torch.randn(3, 257, generator=torch.Generator().manual_seed(0))

    def test_greedy(self):
        out = sample_next(self.logits, temperature=0)
        self.assertEqual(out.shape, (3,))
        self.assertEqual(out.dtype, torch.long)
        self.assertTrue(torch.equal(out, self.logits.argmax(-1)))

    def test_top_k_one_is_greedy(self):
        g = torch.Generator().manual_seed(0)
        for _ in range(5):
            self.assertTrue(
                torch.equal(
                    sample_next(self.logits, 1.5, top_k=1, generator=g), self.logits.argmax(-1)
                )
            )

    def test_top_k_restricts_choices(self):
        g = torch.Generator().manual_seed(0)
        allowed = torch.topk(self.logits, 3, dim=-1).indices
        for _ in range(200):
            out = sample_next(self.logits, 1.0, top_k=3, generator=g)
            for row in range(3):
                self.assertIn(out[row].item(), allowed[row].tolist())

    def test_top_k_larger_than_vocab(self):
        out = sample_next(self.logits, 1.0, top_k=1000, generator=torch.Generator().manual_seed(0))
        self.assertEqual(out.shape, (3,))

    def test_frequencies_follow_softmax(self):
        logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
        g = torch.Generator().manual_seed(0)
        counts = torch.zeros(4)
        for _ in range(4000):
            counts[sample_next(logits, 1.0, generator=g).item()] += 1
        torch.testing.assert_close(counts / 4000, torch.softmax(logits[0], -1), atol=0.03, rtol=0)

    def test_low_temperature_is_almost_greedy(self):
        g = torch.Generator().manual_seed(0)
        out = torch.stack([sample_next(self.logits, 1e-3, generator=g) for _ in range(20)])
        self.assertTrue(torch.all(out == self.logits.argmax(-1)))

    def test_uses_only_given_generator(self):
        before = torch.get_rng_state()
        a = sample_next(self.logits, 1.0, generator=torch.Generator().manual_seed(5))
        b = sample_next(self.logits, 1.0, generator=torch.Generator().manual_seed(5))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            sample_next(self.logits, temperature=-1)
        with self.assertRaises(ValueError):
            sample_next(self.logits, top_k=0)
        with self.assertRaises(ValueError):
            sample_next(self.logits[0], temperature=0)


# ---------------------------------------------------------------------------
# generate (no cache)
# ---------------------------------------------------------------------------
class TestGenerate(unittest.TestCase):
    def test_shape_and_prefix(self):
        m, idx = tiny_model(), prompt()
        out = generate(m, idx, 7, temperature=0)
        self.assertEqual(out.shape, (2, 12))
        self.assertTrue(torch.equal(out[:, :5], idx))

    def test_greedy_matches_manual_loop(self):
        m, idx = tiny_model(), prompt(B=1)
        seq = idx.clone()
        with torch.no_grad():
            for _ in range(6):
                nxt = m(seq)[0][:, -1].argmax(-1, keepdim=True)
                seq = torch.cat([seq, nxt], dim=1)
        self.assertTrue(torch.equal(generate(m, idx, 6, temperature=0), seq))

    def test_runs_past_block_size(self):
        out = generate(tiny_model(), prompt(B=1, T=30), 10, temperature=0)  # 30 + 10 > 32
        self.assertEqual(out.shape, (1, 40))

    def test_stop_token(self):
        m, idx = tiny_model(), prompt(B=1)
        full = generate(m, idx, 10, temperature=0)
        stop = full[0, 7].item()  # third generated token
        first = (full[0, 5:] == stop).nonzero()[0].item() + 5
        out = generate(m, idx, 10, temperature=0, stop_token=stop)
        self.assertTrue(torch.equal(out, full[:, : first + 1]))
        with self.assertRaises(ValueError):
            generate(m, prompt(B=2), 5, stop_token=stop)

    def test_restores_training_mode_and_no_grad(self):
        m = tiny_model()
        m.train()
        out = generate(m, prompt(), 3, temperature=0)
        self.assertTrue(m.training)
        self.assertFalse(out.requires_grad)

    def test_sampling_is_reproducible(self):
        m, idx = tiny_model(), prompt()
        a = generate(
            m, idx, 8, temperature=1.0, top_k=20, generator=torch.Generator().manual_seed(3)
        )
        b = generate(
            m, idx, 8, temperature=1.0, top_k=20, generator=torch.Generator().manual_seed(3)
        )
        self.assertTrue(torch.equal(a, b))


# ---------------------------------------------------------------------------
# KVCache
# ---------------------------------------------------------------------------
class TestKVCache(unittest.TestCase):
    def test_append_and_length(self):
        c = KVCache(2)
        self.assertEqual(c.layers, [None, None])
        self.assertEqual(c.length, 0)
        k, v = torch.randn(1, 4, 3, 8), torch.randn(1, 4, 3, 8)
        K, V = c.append(0, k, v)
        self.assertTrue(torch.equal(K, k))
        c.append(1, k, v)
        self.assertEqual(c.length, 3)
        k2, v2 = torch.randn(1, 4, 2, 8), torch.randn(1, 4, 2, 8)
        K, V = c.append(0, k2, v2)
        self.assertEqual(K.shape, (1, 4, 5, 8))
        self.assertTrue(torch.equal(K[:, :, 3:], k2))
        self.assertTrue(torch.equal(V[:, :, :3], v))
        self.assertEqual(c.length, 5)

    def test_nbytes(self):
        c = KVCache(3)
        for layer in range(3):
            c.append(layer, torch.randn(2, 4, 10, 16), torch.randn(2, 4, 10, 16))
        # 2 (k and v) x 3 layers x B2 x H4 x T10 x D16 x 4 bytes
        self.assertEqual(c.nbytes(), 2 * 3 * 2 * 4 * 10 * 16 * 4)


# ---------------------------------------------------------------------------
# forward_with_cache
# ---------------------------------------------------------------------------
class TestForwardWithCache(unittest.TestCase):
    def setUp(self):
        self.m = tiny_model()
        self.idx = prompt(B=2, T=12)
        with torch.no_grad():
            self.full = self.m(self.idx)[0]

    def test_prefill_matches_full_forward(self):
        cache = KVCache(2)
        logits = forward_with_cache(self.m, self.idx, cache)
        self.assertEqual(logits.shape, (2, 12, 257))
        torch.testing.assert_close(logits, self.full, atol=1e-5, rtol=1e-5)
        self.assertEqual(cache.length, 12)
        self.assertEqual(cache.layers[1][0].shape, (2, 4, 12, 16))

    def test_one_token_at_a_time(self):
        cache = KVCache(2)
        for t in range(12):
            logits = forward_with_cache(self.m, self.idx[:, t : t + 1], cache)
            torch.testing.assert_close(
                logits[:, 0],
                self.full[:, t],
                atol=1e-5,
                rtol=1e-5,
                msg=f"logits differ at position {t}",
            )
            self.assertEqual(cache.length, t + 1)

    def test_chunks(self):
        cache = KVCache(2)
        parts = [
            forward_with_cache(self.m, self.idx[:, a:b], cache)
            for a, b in ((0, 5), (5, 8), (8, 12))
        ]
        torch.testing.assert_close(torch.cat(parts, dim=1), self.full, atol=1e-5, rtol=1e-5)

    def test_block_size_limit(self):
        cache = KVCache(2)
        forward_with_cache(self.m, prompt(B=1, T=30), cache)
        forward_with_cache(self.m, prompt(B=1, T=2), cache)  # exactly 32
        with self.assertRaises(ValueError):
            forward_with_cache(self.m, prompt(B=1, T=1), cache)

    def test_no_grad(self):
        self.assertFalse(forward_with_cache(self.m, self.idx, KVCache(2)).requires_grad)


# ---------------------------------------------------------------------------
# generate_cached
# ---------------------------------------------------------------------------
class TestGenerateCached(unittest.TestCase):
    def test_greedy_matches_uncached(self):
        m, idx = tiny_model(), prompt(B=2, T=6)
        a = generate(m, idx, 20, temperature=0)
        b = generate_cached(m, idx, 20, temperature=0)
        self.assertTrue(torch.equal(a, b))

    def test_sampling_matches_uncached_with_same_seed(self):
        m, idx = tiny_model(seed=3), prompt(B=1, T=4)
        a = generate(
            m, idx, 15, temperature=0.8, top_k=40, generator=torch.Generator().manual_seed(9)
        )
        b = generate_cached(
            m, idx, 15, temperature=0.8, top_k=40, generator=torch.Generator().manual_seed(9)
        )
        self.assertTrue(torch.equal(a, b))

    def test_processes_each_token_once(self):
        m, idx = tiny_model(), prompt(B=1, T=6)
        seen = []
        handle = m.tok_emb.register_forward_hook(lambda mod, inp, out: seen.append(inp[0].numel()))
        try:
            generate_cached(m, idx, 10, temperature=0)
        finally:
            handle.remove()
        self.assertEqual(seen[0], 6, "prefill should process the whole prompt at once")
        self.assertTrue(
            all(n == 1 for n in seen[1:]), "each decode step should process exactly one new token"
        )
        self.assertEqual(sum(seen), 6 + 10 - 1, "the last generated token should not be fed back")

    def test_length_limit(self):
        m = tiny_model()
        self.assertEqual(generate_cached(m, prompt(B=1, T=30), 3, temperature=0).shape, (1, 33))
        with self.assertRaises(ValueError):
            generate_cached(m, prompt(B=1, T=30), 4, temperature=0)
        self.assertTrue(torch.equal(generate_cached(m, prompt(B=1), 0), prompt(B=1)))

    def test_stop_token(self):
        m, idx = tiny_model(), prompt(B=1)
        full = generate_cached(m, idx, 10, temperature=0)
        stop = full[0, 8].item()
        first = (full[0, 5:] == stop).nonzero()[0].item() + 5
        out = generate_cached(m, idx, 10, temperature=0, stop_token=stop)
        self.assertTrue(torch.equal(out, full[:, : first + 1]))

    def test_restores_training_mode(self):
        m = tiny_model(dropout=0.2)
        m.train()
        a = generate_cached(m, prompt(), 5, temperature=0)
        b = generate(m, prompt(), 5, temperature=0)
        self.assertTrue(m.training)
        self.assertTrue(torch.equal(a, b), "dropout should be off during generation")


# ---------------------------------------------------------------------------
# Accelerators (run only where MPS / CUDA is available)
# ---------------------------------------------------------------------------
class TestAccelerator(unittest.TestCase):
    def run_on(self, device):
        m, idx = tiny_model(), prompt(B=2, T=6)
        expected = generate(m, idx, 10, temperature=0)
        m = m.to(device)
        got = generate_cached(m, idx.to(device), 10, temperature=0)
        self.assertEqual(got.device.type, device)
        self.assertTrue(torch.equal(got.cpu(), expected))
        sampled = generate_cached(
            m, idx.to(device), 5, temperature=1.0, generator=torch.Generator().manual_seed(0)
        )
        self.assertEqual(sampled.shape, (2, 11))

    @unittest.skipUnless(torch.backends.mps.is_available(), "no Apple GPU (MPS) on this machine")
    def test_mps(self):
        self.run_on("mps")

    @unittest.skipUnless(torch.cuda.is_available(), "no NVIDIA GPU (CUDA) on this machine")
    def test_cuda(self):
        self.run_on("cuda")


if __name__ == "__main__":
    unittest.main()
