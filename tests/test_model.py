"""Tests for the MLP, the pre-LN block and the GPT model.

Run: python3 -m unittest tests.test_model -v
"""

import math
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt.attention import MultiHeadSelfAttention
from minigpt.model import GPT, MLP, Block, GPTConfig, shift_for_next_token

TINY = dict(vocab_size=257, block_size=32, n_layer=2, n_head=4, d_model=64)


def tiny(**overrides):
    return GPTConfig(**{**TINY, **overrides})


def expected_params(c: GPTConfig) -> int:
    C = c.d_model
    per_block = 12 * C * C + (
        13 * C if c.bias else 4 * C
    )  # the 4C of LayerNorm parameters is always present
    return c.vocab_size * C + c.block_size * C + c.n_layer * per_block + 2 * C


# ---------------------------------------------------------------------------
# shift_for_next_token
# ---------------------------------------------------------------------------
class TestShift(unittest.TestCase):
    def test_shift(self):
        x, y = shift_for_next_token(torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]]))
        self.assertEqual(x.tolist(), [[10, 11, 12], [20, 21, 22]])
        self.assertEqual(y.tolist(), [[11, 12, 13], [21, 22, 23]])

    def test_every_target_is_the_next_input(self):
        seq = torch.randint(0, 257, (3, 9))
        x, y = shift_for_next_token(seq)
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))

    def test_invalid(self):
        for bad in (torch.tensor([1, 2, 3]), torch.tensor([[1]])):
            with self.subTest(shape=tuple(bad.shape)), self.assertRaises(ValueError):
                shift_for_next_token(bad)


# ---------------------------------------------------------------------------
# MLP / Block
# ---------------------------------------------------------------------------
class TestMLPAndBlock(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_mlp_structure(self):
        mlp = MLP(tiny())
        self.assertEqual((mlp.fc.in_features, mlp.fc.out_features), (64, 256))
        self.assertEqual((mlp.proj.in_features, mlp.proj.out_features), (256, 64))
        self.assertIsInstance(mlp.act, nn.GELU)
        self.assertIsInstance(mlp.dropout, nn.Dropout)
        x = torch.randn(2, 5, 64)
        mlp.eval()
        torch.testing.assert_close(mlp(x), mlp.proj(F.gelu(mlp.fc(x))))

    def test_mlp_respects_bias_flag(self):
        mlp = MLP(tiny(bias=False))
        self.assertIsNone(mlp.fc.bias)
        self.assertIsNone(mlp.proj.bias)

    def test_block_structure(self):
        b = Block(tiny())
        self.assertIsInstance(b.ln1, nn.LayerNorm)
        self.assertIsInstance(b.ln2, nn.LayerNorm)
        self.assertIsInstance(b.attn, MultiHeadSelfAttention)
        self.assertIsInstance(b.mlp, MLP)
        self.assertEqual(b.attn.n_heads, 4)

    def test_block_is_pre_ln_with_residuals(self):
        b = Block(tiny()).eval()
        x = torch.randn(2, 6, 64)
        h = x + b.attn(b.ln1(x))
        expected = h + b.mlp(b.ln2(h))
        torch.testing.assert_close(b(x), expected)

    def test_block_keeps_shape(self):
        self.assertEqual(Block(tiny())(torch.randn(3, 7, 64)).shape, (3, 7, 64))


# ---------------------------------------------------------------------------
# GPT structure and initialization
# ---------------------------------------------------------------------------
class TestGPTStructure(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_submodules(self):
        c = tiny()
        m = GPT(c)
        self.assertIs(m.config, c)
        self.assertEqual(tuple(m.tok_emb.weight.shape), (257, 64))
        self.assertEqual(tuple(m.pos_emb.weight.shape), (32, 64))
        self.assertIsInstance(m.drop, nn.Dropout)
        self.assertIsInstance(m.blocks, nn.ModuleList)
        self.assertEqual(len(m.blocks), 2)
        self.assertTrue(all(isinstance(b, Block) for b in m.blocks))
        self.assertIsInstance(m.ln_f, nn.LayerNorm)
        self.assertIsNone(m.lm_head.bias)

    def test_weight_tying(self):
        m = GPT(tiny())
        self.assertIs(m.lm_head.weight, m.tok_emb.weight)

    def test_param_count_tiny(self):
        for c in (tiny(), tiny(bias=False), tiny(n_layer=3, d_model=96, n_head=3)):
            with self.subTest(config=c):
                self.assertEqual(GPT(c).num_params(), expected_params(c))

    def test_default_config_size(self):
        m = GPT(GPTConfig())
        self.assertEqual(m.num_params(), expected_params(GPTConfig()))
        self.assertTrue(5_000_000 <= m.num_params() <= 15_000_000, m.num_params())

    def test_initialization(self):
        torch.manual_seed(0)
        c = GPTConfig(block_size=64, n_layer=4, n_head=4, d_model=256)
        m = GPT(c)
        resid_std = 0.02 / math.sqrt(2 * c.n_layer)
        for i, b in enumerate(m.blocks):
            with self.subTest(block=i):
                self.assertAlmostEqual(b.attn.qkv.weight.std().item(), 0.02, delta=0.002)
                self.assertAlmostEqual(b.mlp.fc.weight.std().item(), 0.02, delta=0.002)
                self.assertAlmostEqual(
                    b.attn.proj.weight.std().item(), resid_std, delta=resid_std * 0.1
                )
                self.assertAlmostEqual(
                    b.mlp.proj.weight.std().item(), resid_std, delta=resid_std * 0.1
                )
                self.assertTrue(torch.all(b.attn.qkv.bias == 0))
                self.assertTrue(torch.all(b.mlp.proj.bias == 0))
                self.assertTrue(torch.all(b.ln1.weight == 1) and torch.all(b.ln1.bias == 0))
        self.assertAlmostEqual(m.tok_emb.weight.std().item(), 0.02, delta=0.002)
        self.assertAlmostEqual(m.pos_emb.weight.std().item(), 0.02, delta=0.002)


# ---------------------------------------------------------------------------
# GPT forward pass and loss
# ---------------------------------------------------------------------------
class TestGPTForward(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = GPT(tiny()).eval()

    def test_shapes_without_targets(self):
        logits, loss = self.m(torch.randint(0, 257, (3, 10)))
        self.assertEqual(logits.shape, (3, 10, 257))
        self.assertIsNone(loss)

    def test_forward_matches_manual_composition(self):
        idx = torch.randint(0, 257, (2, 12))
        m = self.m
        x = m.tok_emb(idx) + m.pos_emb(torch.arange(12))
        for b in m.blocks:
            x = b(x)
        expected = m.lm_head(m.ln_f(x))
        logits, _ = m(idx)
        torch.testing.assert_close(logits, expected)

    def test_loss_is_mean_cross_entropy(self):
        idx = torch.randint(0, 257, (2, 8))
        targets = torch.randint(0, 257, (2, 8))
        logits, loss = self.m(idx, targets)
        self.assertEqual(loss.dim(), 0)
        logp = torch.log_softmax(logits, dim=-1)
        manual = -logp.gather(-1, targets.unsqueeze(-1)).mean()
        torch.testing.assert_close(loss, manual)

    def test_initial_loss_is_close_to_uniform(self):
        torch.manual_seed(1)
        m = GPT(GPTConfig()).eval()
        idx = torch.randint(0, 256, (4, 64))
        _, loss = m(idx, torch.randint(0, 256, (4, 64)))
        self.assertLess(abs(loss.item() - math.log(257)), 0.25, loss.item())

    def test_ignore_index(self):
        idx = torch.randint(0, 257, (2, 8))
        targets = torch.randint(0, 257, (2, 8))
        masked = targets.clone()
        masked[:, :5] = -100  # only the last 3 positions count
        logits, loss = self.m(idx, masked)
        manual = F.cross_entropy(logits[:, 5:].reshape(-1, 257), targets[:, 5:].reshape(-1))
        torch.testing.assert_close(loss, manual)

    def test_shorter_sequences_work(self):
        logits, _ = self.m(torch.randint(0, 257, (2, 1)))
        self.assertEqual(logits.shape, (2, 1, 257))
        logits, _ = self.m(torch.randint(0, 257, (2, 32)))  # exactly block_size
        self.assertEqual(logits.shape, (2, 32, 257))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.m(torch.randint(0, 257, (2, 33)))  # longer than block_size
        with self.assertRaises(ValueError):
            self.m(torch.randint(0, 257, (10,)))  # not 2-D
        with self.assertRaises(ValueError):
            self.m(torch.randint(0, 257, (2, 8)), torch.randint(0, 257, (2, 7)))

    def test_future_tokens_do_not_change_past_logits(self):
        idx = torch.randint(0, 257, (2, 16))
        other = idx.clone()
        other[:, 10:] = torch.randint(0, 257, (2, 6))
        a, _ = self.m(idx)
        b, _ = self.m(other)
        torch.testing.assert_close(a[:, :10], b[:, :10])

    def test_position_matters(self):
        # The same token at different positions must give different outputs (position embeddings in use).
        # Without them the difference is float noise (~1e-7); with them it exceeds 0.1.
        idx = torch.full((1, 6), 65)
        logits, _ = self.m(idx)
        self.assertGreater((logits[0, 0] - logits[0, 5]).abs().max().item(), 1e-2)

    def test_dropout_only_in_training_mode(self):
        m = GPT(tiny(dropout=0.3))
        idx = torch.randint(0, 257, (2, 10))
        m.train()
        self.assertFalse(torch.allclose(m(idx)[0], m(idx)[0]))
        m.eval()
        torch.testing.assert_close(m(idx)[0], m(idx)[0])


# ---------------------------------------------------------------------------
# Learning: overfit one fixed batch
# ---------------------------------------------------------------------------
class TestCanLearn(unittest.TestCase):
    def test_overfits_one_batch(self):
        torch.manual_seed(0)
        m = GPT(tiny())
        text = list(
            b"Once upon a time, there was a little cat named Kit. Kit liked to play with a red ball every day."
        )
        seq = torch.tensor([text[i : i + 33] for i in (0, 10, 20, 30)])
        x, y = shift_for_next_token(seq)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        first = None
        for _ in range(200):
            _, loss = m(x, y)
            first = first if first is not None else loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertGreater(first, 5.0)
        self.assertLess(loss.item(), 0.05, "200 steps on one batch should nearly memorize it")

    def test_all_parameters_get_gradients(self):
        torch.manual_seed(0)
        m = GPT(tiny())
        x, y = shift_for_next_token(torch.randint(0, 257, (2, 17)))
        _, loss = m(x, y)
        loss.backward()
        for name, p in m.named_parameters():
            with self.subTest(param=name):
                self.assertIsNotNone(p.grad)
                self.assertGreater(p.grad.abs().sum().item(), 0)


# ---------------------------------------------------------------------------
# Accelerators (run only where MPS / CUDA is available)
# ---------------------------------------------------------------------------
class TestAccelerator(unittest.TestCase):
    def run_on(self, device):
        torch.manual_seed(0)
        m = GPT(tiny()).eval()
        idx = torch.randint(0, 257, (2, 20))
        targets = torch.randint(0, 257, (2, 20))
        expected_logits, expected_loss = m(idx, targets)
        m = m.to(device)
        logits, loss = m(idx.to(device), targets.to(device))
        self.assertEqual(logits.device.type, device)
        torch.testing.assert_close(logits.cpu(), expected_logits, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(loss.cpu(), expected_loss, atol=1e-4, rtol=1e-4)

    @unittest.skipUnless(torch.backends.mps.is_available(), "no Apple GPU (MPS) on this machine")
    def test_mps(self):
        self.run_on("mps")

    @unittest.skipUnless(torch.cuda.is_available(), "no NVIDIA GPU (CUDA) on this machine")
    def test_cuda(self):
        self.run_on("cuda")


if __name__ == "__main__":
    unittest.main()
