"""第 2 步的测试。全部通过就算完成。

运行：python3 -m unittest tests.test_attention -v
"""
import math
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

import minigpt.attention as attn_module
from minigpt.attention import MultiHeadSelfAttention, attention, causal_mask

T_, F_ = True, False


def forbid_builtin_attention():
    """在 with 块里调用 PyTorch 自带的注意力实现就会直接报错。"""
    err = AssertionError("第 2 步要手写注意力：不要调用 PyTorch 自带的注意力实现")
    patches = [
        mock.patch.object(F, "scaled_dot_product_attention", side_effect=err),
        mock.patch.object(F, "multi_head_attention_forward", side_effect=err),
    ]
    for name in ("scaled_dot_product_attention", "multi_head_attention_forward"):
        if hasattr(attn_module, name):
            patches.append(mock.patch.object(attn_module, name, side_effect=err))
    return patches


class NoBuiltinAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        for p in forbid_builtin_attention():
            p.start()
            self.addCleanup(p.stop)


# ---------------------------------------------------------------------------
# causal_mask
# ---------------------------------------------------------------------------
class TestCausalMask(unittest.TestCase):
    def test_square_is_lower_triangular(self):
        m = causal_mask(3, 3)
        self.assertEqual(m.dtype, torch.bool)
        self.assertEqual(m.tolist(), [[T_, F_, F_], [T_, T_, F_], [T_, T_, T_]])
        self.assertTrue(torch.equal(causal_mask(6, 6), torch.ones(6, 6).tril().bool()))

    def test_fewer_queries_than_keys(self):
        self.assertEqual(causal_mask(2, 4).tolist(), [[T_, T_, T_, F_], [T_, T_, T_, T_]])
        self.assertEqual(causal_mask(1, 5).tolist(), [[T_] * 5])

    def test_device_argument(self):
        self.assertEqual(causal_mask(2, 2, device="cpu").device.type, "cpu")

    def test_invalid_lengths(self):
        for q_len, k_len in ((0, 3), (3, 0), (4, 3), (-1, 2)):
            with self.subTest(q_len=q_len, k_len=k_len), self.assertRaises(ValueError):
                causal_mask(q_len, k_len)


# ---------------------------------------------------------------------------
# attention()
# ---------------------------------------------------------------------------
class TestAttentionFunction(NoBuiltinAttention):
    def test_shapes(self):
        q = torch.randn(2, 3, 5, 8)
        k = torch.randn(2, 3, 7, 8)
        v = torch.randn(2, 3, 7, 8)
        out, w = attention(q, k, v)
        self.assertEqual(out.shape, (2, 3, 5, 8))
        self.assertEqual(w.shape, (2, 3, 5, 7))

    def test_rows_sum_to_one_and_masked_weights_are_zero(self):
        q, k, v = (torch.randn(2, 4, 6, 8) for _ in range(3))
        mask = causal_mask(6, 6)
        _, w = attention(q, k, v, mask)
        torch.testing.assert_close(w.sum(-1), torch.ones(2, 4, 6))
        self.assertTrue(torch.all(w[..., ~mask] == 0))

    def test_identical_keys_give_uniform_weights(self):
        # 所有键都一样 → 每个查询对它能看的位置平均分配注意力：第 i 行是 1/(i+1)
        q = torch.randn(1, 1, 4, 8)
        k = torch.zeros(1, 1, 4, 8)
        v = torch.randn(1, 1, 4, 8)
        _, w = attention(q, k, v, causal_mask(4, 4))
        for i in range(4):
            torch.testing.assert_close(w[0, 0, i, : i + 1], torch.full((i + 1,), 1 / (i + 1)))

    def test_matches_pytorch_causal(self):
        q, k, v = (torch.randn(2, 4, 10, 16) for _ in range(3))
        out, _ = attention(q, k, v, causal_mask(10, 10))
        mock.patch.stopall()  # 下面要用 PyTorch 自带实现来对答案
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.testing.assert_close(out, expected)

    def test_matches_pytorch_without_mask(self):
        q, k, v = torch.randn(3, 5, 64), torch.randn(3, 9, 64), torch.randn(3, 9, 64)
        out, _ = attention(q, k, v)
        mock.patch.stopall()
        # 这里没有遮挡；如果漏了除以 sqrt(D)，D=64 时会差很多
        torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v))

    def test_matches_pytorch_kv_cache_shape(self):
        # 2 个新查询，4 个键（前 2 个是缓存的）
        q, k, v = torch.randn(1, 2, 2, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8)
        mask = causal_mask(2, 4)
        out, _ = attention(q, k, v, mask)
        mock.patch.stopall()
        torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, attn_mask=mask))

    def test_large_scores_are_stable(self):
        q, k, v = (torch.randn(1, 2, 8, 16) * 1000 for _ in range(3))
        out, w = attention(q, k, v, causal_mask(8, 8))
        self.assertFalse(torch.isnan(out).any())
        torch.testing.assert_close(w.sum(-1), torch.ones(1, 2, 8))

    def test_dropout_applies_to_output_not_returned_weights(self):
        q, k, v = (torch.randn(1, 1, 6, 8) for _ in range(3))
        drop = nn.Dropout(0.9).train()
        out, w = attention(q, k, v, causal_mask(6, 6), drop)
        torch.testing.assert_close(w.sum(-1), torch.ones(1, 1, 6))
        out_plain, _ = attention(q, k, v, causal_mask(6, 6))
        self.assertFalse(torch.allclose(out, out_plain))

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            attention(torch.randn(1, 4, 8), torch.randn(1, 4, 6), torch.randn(1, 4, 6))
        with self.assertRaises(ValueError):
            attention(torch.randn(1, 4, 8), torch.randn(1, 4, 8), torch.randn(1, 5, 8))


# ---------------------------------------------------------------------------
# MultiHeadSelfAttention
# ---------------------------------------------------------------------------
class TestMultiHeadSelfAttention(NoBuiltinAttention):
    def test_shapes(self):
        m = MultiHeadSelfAttention(32, 4)
        self.assertEqual((m.d_model, m.n_heads, m.head_dim), (32, 4, 8))
        out, w = m(torch.randn(2, 5, 32), return_weights=True)
        self.assertEqual(out.shape, (2, 5, 32))
        self.assertEqual(w.shape, (2, 4, 5, 5))
        self.assertIsInstance(m(torch.randn(2, 5, 32)), torch.Tensor)

    def test_parameter_count(self):
        # qkv: 32×96 + 96，proj: 32×32 + 32
        self.assertEqual(sum(p.numel() for p in MultiHeadSelfAttention(32, 4).parameters()), 4 * 32 * 32 + 4 * 32)
        self.assertEqual(sum(p.numel() for p in MultiHeadSelfAttention(32, 4, bias=False).parameters()), 4 * 32 * 32)

    def test_submodule_names(self):
        m = MultiHeadSelfAttention(16, 2, dropout=0.1)
        self.assertIsInstance(m.qkv, nn.Linear)
        self.assertEqual((m.qkv.in_features, m.qkv.out_features), (16, 48))
        self.assertIsInstance(m.proj, nn.Linear)
        self.assertEqual((m.proj.in_features, m.proj.out_features), (16, 16))
        self.assertIsInstance(m.attn_dropout, nn.Dropout)
        self.assertIsInstance(m.resid_dropout, nn.Dropout)

    def test_invalid_config(self):
        for d_model, n_heads in ((30, 4), (32, 0), (0, 4)):
            with self.subTest(d_model=d_model, n_heads=n_heads), self.assertRaises(ValueError):
                MultiHeadSelfAttention(d_model, n_heads)

    def test_invalid_input(self):
        m = MultiHeadSelfAttention(16, 2)
        for x in (torch.randn(4, 16), torch.randn(1, 4, 8)):
            with self.subTest(shape=tuple(x.shape)), self.assertRaises(ValueError):
                m(x)

    def test_future_tokens_do_not_change_past_outputs(self):
        m = MultiHeadSelfAttention(32, 4).eval()
        x = torch.randn(2, 8, 32)
        y = x.clone()
        y[:, 5:] = torch.randn(2, 3, 32)  # 只改第 5 个位置之后
        out_x, out_y = m(x), m(y)
        torch.testing.assert_close(out_x[:, :5], out_y[:, :5])
        self.assertFalse(torch.allclose(out_x[:, 5:], out_y[:, 5:]))

    def test_gradient_does_not_flow_from_future(self):
        m = MultiHeadSelfAttention(16, 2).eval()
        x = torch.randn(1, 6, 16, requires_grad=True)
        m(x)[0, 2].sum().backward()
        self.assertTrue(torch.all(x.grad[0, 3:] == 0), "位置 2 的输出不应依赖位置 3 以后的输入")
        self.assertTrue(torch.all(x.grad[0, :3].abs().sum(-1) > 0))

    def test_samples_in_batch_are_independent(self):
        m = MultiHeadSelfAttention(16, 2).eval()
        x = torch.randn(3, 5, 16)
        y = x.clone()
        y[1] = torch.randn(5, 16)
        torch.testing.assert_close(m(x)[[0, 2]], m(y)[[0, 2]])

    def test_single_token(self):
        m = MultiHeadSelfAttention(16, 4).eval()
        out, w = m(torch.randn(2, 1, 16), return_weights=True)
        self.assertEqual(out.shape, (2, 1, 16))
        torch.testing.assert_close(w, torch.ones(2, 4, 1, 1))

    def test_dropout_only_in_training_mode(self):
        m = MultiHeadSelfAttention(32, 4, dropout=0.5)
        x = torch.randn(2, 6, 32)
        m.train()
        self.assertFalse(torch.allclose(m(x), m(x)))
        m.eval()
        torch.testing.assert_close(m(x), m(x))


class TestMatchesPyTorch(unittest.TestCase):
    """把你的权重拷进 nn.MultiheadAttention，两边输出必须一致。
    q/k/v 的切法、分头的 view/transpose 有任何一步不对，这里都会失败。"""

    def check(self, d_model, n_heads, bias):
        torch.manual_seed(1)
        ours = MultiHeadSelfAttention(d_model, n_heads, bias=bias).eval()
        ref = nn.MultiheadAttention(d_model, n_heads, bias=bias, batch_first=True).eval()
        with torch.no_grad():
            ref.in_proj_weight.copy_(ours.qkv.weight)
            ref.out_proj.weight.copy_(ours.proj.weight)
            if bias:
                ref.in_proj_bias.copy_(ours.qkv.bias)
                ref.out_proj.bias.copy_(ours.proj.bias)

        x = torch.randn(3, 7, d_model)
        with torch.no_grad():
            out, w = ours(x, return_weights=True)
            # nn.MultiheadAttention 的 bool mask 含义相反：True = 不许看
            ref_out, ref_w = ref(x, x, x, attn_mask=~causal_mask(7, 7), need_weights=True,
                                 average_attn_weights=False)
        torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(w, ref_w, atol=1e-5, rtol=1e-4)

    def test_with_bias(self):
        self.check(32, 4, bias=True)

    def test_without_bias(self):
        self.check(24, 3, bias=False)

    def test_single_head(self):
        self.check(16, 1, bias=True)


# ---------------------------------------------------------------------------
# 在 GPU 上跑（只有本机有 MPS / CUDA 才会执行，否则显示 skipped）
# ---------------------------------------------------------------------------
class TestAccelerator(unittest.TestCase):
    def run_on(self, device):
        torch.manual_seed(0)
        m = MultiHeadSelfAttention(32, 4).eval()
        x = torch.randn(2, 9, 32)
        expected = m(x)
        got = m.to(device)(x.to(device))
        self.assertEqual(got.device.type, device)
        torch.testing.assert_close(got.cpu(), expected, atol=1e-4, rtol=1e-4)

    @unittest.skipUnless(torch.backends.mps.is_available(), "这台机器没有 Apple GPU（MPS）")
    def test_mps(self):
        self.run_on("mps")

    @unittest.skipUnless(torch.cuda.is_available(), "这台机器没有 NVIDIA GPU（CUDA）")
    def test_cuda(self):
        self.run_on("cuda")


if __name__ == "__main__":
    unittest.main()
