"""第 4 步的测试。全部通过就算完成。

运行：python3 -m unittest tests.test_train -v
"""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

import minigpt.train as train_module
from minigpt.model import GPT, GPTConfig, shift_for_next_token
from minigpt.train import (
    TrainConfig,
    configure_optimizer,
    evaluate,
    get_batch,
    load_checkpoint,
    load_tokens,
    lr_at,
    save_checkpoint,
    train,
    train_step,
)

TINY_MODEL = dict(vocab_size=257, block_size=16, n_layer=2, n_head=2, d_model=32)


def tiny_model(seed=0, **overrides):
    torch.manual_seed(seed)
    return GPT(GPTConfig(**{**TINY_MODEL, **overrides}))


def write_bin(path: Path, ids) -> None:
    import array
    import sys
    arr = array.array("H", ids)
    if sys.byteorder != "little":
        arr.byteswap()
    path.write_bytes(arr.tobytes())


def make_data_dir(root: Path) -> Path:
    text = ("Once upon a time, Tom had a red ball. Tom liked to play with the ball. "
            "One day Lily came to play too. They were happy. ")
    stories = [text.replace("Tom", name) for name in ("Tom", "Ben", "Max", "Sam", "Kit")]
    tokens = []
    for s in stories * 8:
        tokens.extend(s.encode("utf-8"))
        tokens.append(256)
    data = root / "data"
    data.mkdir()
    write_bin(data / "train.bin", tokens)
    write_bin(data / "val.bin", tokens[:1200])
    return data


# ---------------------------------------------------------------------------
# get_batch
# ---------------------------------------------------------------------------
class TestGetBatch(unittest.TestCase):
    def test_shapes_and_contiguous_windows(self):
        data = torch.arange(100)
        x, y = get_batch(data, 6, 8, torch.Generator().manual_seed(0))
        self.assertEqual(x.shape, (6, 8))
        self.assertEqual(y.shape, (6, 8))
        for row_x, row_y in zip(x, y):
            start = row_x[0].item()
            self.assertTrue(torch.equal(row_x, torch.arange(start, start + 8)))
            self.assertTrue(torch.equal(row_y, row_x + 1))

    def test_all_valid_starts_reachable_and_no_overflow(self):
        data = torch.arange(13)  # block_size 8 → 合法起点 0..4
        g = torch.Generator().manual_seed(0)
        starts = set()
        for _ in range(50):
            x, y = get_batch(data, 4, 8, g)
            starts.update(x[:, 0].tolist())
            self.assertLessEqual(y.max().item(), 12)
        self.assertEqual(starts, {0, 1, 2, 3, 4})

    def test_exact_length(self):
        x, y = get_batch(torch.arange(9), 3, 8, torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(x, torch.arange(8).repeat(3, 1)))

    def test_deterministic_and_only_uses_given_generator(self):
        data = torch.arange(1000)
        before = torch.get_rng_state()
        a = get_batch(data, 4, 16, torch.Generator().manual_seed(42))
        b = get_batch(data, 4, 16, torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(before, torch.get_rng_state()), "不应使用全局随机数")
        self.assertTrue(torch.equal(a[0], b[0]))

    def test_generator_advances(self):
        g = torch.Generator().manual_seed(0)
        data = torch.arange(10_000)
        self.assertFalse(torch.equal(get_batch(data, 8, 16, g)[0], get_batch(data, 8, 16, g)[0]))

    def test_invalid(self):
        g = torch.Generator().manual_seed(0)
        with self.assertRaises(ValueError):
            get_batch(torch.arange(8), 2, 8, g)
        with self.assertRaises(ValueError):
            get_batch(torch.arange(100).view(10, 10), 2, 4, g)


# ---------------------------------------------------------------------------
# lr_at
# ---------------------------------------------------------------------------
class TestLrAt(unittest.TestCase):
    KW = dict(max_lr=1.0, min_lr=0.1, warmup_steps=10, max_steps=110)

    def test_warmup(self):
        self.assertAlmostEqual(lr_at(0, **self.KW), 0.1)
        self.assertAlmostEqual(lr_at(4, **self.KW), 0.5)
        self.assertAlmostEqual(lr_at(9, **self.KW), 1.0)

    def test_cosine_decay(self):
        self.assertAlmostEqual(lr_at(10, **self.KW), 1.0)
        self.assertAlmostEqual(lr_at(60, **self.KW), 0.55)  # 一半：(1.0 + 0.1) / 2
        self.assertAlmostEqual(lr_at(110, **self.KW), 0.1)
        self.assertAlmostEqual(lr_at(1000, **self.KW), 0.1)
        values = [lr_at(s, **self.KW) for s in range(10, 111)]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def test_no_warmup(self):
        self.assertAlmostEqual(lr_at(0, max_lr=3e-4, min_lr=3e-5, warmup_steps=0, max_steps=100), 3e-4)

    def test_invalid(self):
        for kw in (dict(max_lr=1, min_lr=0.1, warmup_steps=-1, max_steps=10),
                   dict(max_lr=1, min_lr=0.1, warmup_steps=20, max_steps=10),
                   dict(max_lr=1, min_lr=2, warmup_steps=0, max_steps=10),
                   dict(max_lr=1, min_lr=0.1, warmup_steps=0, max_steps=0)):
            with self.subTest(**kw), self.assertRaises(ValueError):
                lr_at(0, **kw)


# ---------------------------------------------------------------------------
# configure_optimizer
# ---------------------------------------------------------------------------
class TestConfigureOptimizer(unittest.TestCase):
    def test_two_groups(self):
        m = tiny_model()
        opt = configure_optimizer(m, lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
        self.assertIsInstance(opt, torch.optim.AdamW)
        self.assertEqual(len(opt.param_groups), 2)
        decay, no_decay = opt.param_groups
        self.assertEqual(decay["weight_decay"], 0.1)
        self.assertEqual(no_decay["weight_decay"], 0.0)
        self.assertTrue(all(p.dim() >= 2 for p in decay["params"]))
        self.assertTrue(all(p.dim() < 2 for p in no_decay["params"]))
        self.assertEqual(decay["lr"], 1e-3)
        self.assertEqual(tuple(decay["betas"]), (0.9, 0.95))

    def test_every_parameter_exactly_once(self):
        m = tiny_model()
        opt = configure_optimizer(m, lr=1e-3, weight_decay=0.1)
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in m.parameters()})

    def test_specific_parameters(self):
        m = tiny_model()
        decay, no_decay = configure_optimizer(m, lr=1e-3, weight_decay=0.1).param_groups
        in_decay = {id(p) for p in decay["params"]}
        in_no_decay = {id(p) for p in no_decay["params"]}
        self.assertIn(id(m.tok_emb.weight), in_decay)
        self.assertIn(id(m.blocks[0].attn.qkv.weight), in_decay)
        self.assertIn(id(m.blocks[0].attn.qkv.bias), in_no_decay)
        self.assertIn(id(m.blocks[0].ln1.weight), in_no_decay)
        self.assertIn(id(m.ln_f.bias), in_no_decay)

    def test_skips_frozen_parameters(self):
        m = tiny_model()
        m.pos_emb.weight.requires_grad_(False)
        opt = configure_optimizer(m, lr=1e-3, weight_decay=0.1)
        ids = {id(p) for g in opt.param_groups for p in g["params"]}
        self.assertNotIn(id(m.pos_emb.weight), ids)


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------
def manual_eval(model, data, T, starts=None, include_tail=True):
    """逐个窗口算 loss 的总和 / 目标数，用来对答案。"""
    n = len(data)
    if starts is None:
        starts = [s for s in range(0, n - 1, T) if s + T + 1 <= n]
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        windows = [data[s:s + T + 1] for s in starts]
        if include_tail:
            last = starts[-1] + T if starts else 0
            if n - last >= 2:
                windows.append(data[last:])
        for w in windows:
            x, y = shift_for_next_token(w.unsqueeze(0))
            logits, _ = model(x)
            total += F.cross_entropy(logits.reshape(-1, 257), y.reshape(-1), reduction="sum").item()
            count += y.numel()
    return total / count


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.m = tiny_model()
        self.data = torch.randint(0, 257, (16 * 7 + 6,), generator=torch.Generator().manual_seed(3))

    def test_matches_manual_computation_with_tail(self):
        got = evaluate(self.m, self.data, 16, batch_size=3)
        self.assertAlmostEqual(got, manual_eval(self.m, self.data, 16), places=5)

    def test_batch_size_does_not_change_result(self):
        a = evaluate(self.m, self.data, 16, batch_size=1)
        b = evaluate(self.m, self.data, 16, batch_size=4)
        self.assertAlmostEqual(a, b, places=5)

    def test_max_batches(self):
        got = evaluate(self.m, self.data, 16, batch_size=2, max_batches=2)
        expected = manual_eval(self.m, self.data, 16, starts=[0, 16, 32, 48], include_tail=False)
        self.assertAlmostEqual(got, expected, places=5)

    def test_short_data(self):
        data = torch.randint(0, 257, (10,))
        self.assertAlmostEqual(evaluate(self.m, data, 16, batch_size=2), manual_eval(self.m, data, 16), places=5)
        with self.assertRaises(ValueError):
            evaluate(self.m, torch.tensor([5]), 16, batch_size=2)

    def test_restores_mode_and_uses_no_randomness(self):
        m = tiny_model(dropout=0.5)
        m.train()
        before = torch.get_rng_state()
        a = evaluate(m, self.data, 16, batch_size=2)
        b = evaluate(m, self.data, 16, batch_size=2)
        self.assertEqual(a, b, "评估时应关闭 dropout")
        self.assertTrue(m.training, "评估后应恢复训练模式")
        self.assertTrue(torch.equal(before, torch.get_rng_state()), "评估不应使用全局随机数")
        m.eval()
        evaluate(m, self.data, 16, batch_size=2)
        self.assertFalse(m.training)

    def test_no_gradients(self):
        evaluate(self.m, self.data, 16, batch_size=2)
        self.assertTrue(all(p.grad is None for p in self.m.parameters()))


# ---------------------------------------------------------------------------
# train_step
# ---------------------------------------------------------------------------
class TestTrainStep(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(1)
        self.x, self.y = shift_for_next_token(torch.randint(0, 257, (8, 17), generator=g))

    def test_gradient_accumulation_equals_big_batch(self):
        m1 = tiny_model()
        m2 = copy.deepcopy(m1)
        o1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
        o2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
        l1, n1 = train_step(m1, o1, [(self.x, self.y)], grad_clip=1.0)
        l2, n2 = train_step(m2, o2, [(self.x[:4], self.y[:4]), (self.x[4:], self.y[4:])], grad_clip=1.0)
        self.assertAlmostEqual(l1, l2, places=5)
        self.assertAlmostEqual(n1, n2, places=4)
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            torch.testing.assert_close(p1, p2, atol=1e-6, rtol=1e-5)

    def test_returns_loss_before_update(self):
        m = tiny_model()
        with torch.no_grad():
            expected = m(self.x, self.y)[1].item()
        loss, _ = train_step(m, torch.optim.AdamW(m.parameters(), lr=1e-3), [(self.x, self.y)], 1.0)
        self.assertIsInstance(loss, float)
        self.assertAlmostEqual(loss, expected, places=5)

    def _sgd_step(self, grad_clip):
        m = tiny_model()
        before = [p.detach().clone() for p in m.parameters()]
        _, norm = train_step(m, torch.optim.SGD(m.parameters(), lr=1.0), [(self.x, self.y)], grad_clip)
        delta = torch.sqrt(sum(((p - b) ** 2).sum() for p, b in zip(m.parameters(), before)))
        return norm, delta.item()

    def test_gradient_clipping(self):
        # SGD 且 lr=1 时，参数变化量就是（裁剪后的）梯度
        norm, delta = self._sgd_step(grad_clip=0.05)
        self.assertGreater(norm, 0.05, "返回的应该是裁剪前的梯度范数")
        self.assertAlmostEqual(delta, 0.05, places=4)

    def test_no_clipping_when_zero(self):
        norm, delta = self._sgd_step(grad_clip=0)
        self.assertAlmostEqual(delta, norm, places=4)

    def test_gradients_reset_every_step(self):
        m = tiny_model()
        opt = torch.optim.SGD(m.parameters(), lr=0.0)  # lr=0：参数不变
        train_step(m, opt, [(self.x, self.y)], 0)
        first = m.tok_emb.weight.grad.clone()
        train_step(m, opt, [(self.x, self.y)], 0)
        torch.testing.assert_close(m.tok_emb.weight.grad, first, msg="每一步开始前要清空旧梯度")

    def test_empty(self):
        m = tiny_model()
        with self.assertRaises(ValueError):
            train_step(m, torch.optim.SGD(m.parameters(), lr=0.1), [], 1.0)


# ---------------------------------------------------------------------------
# save_checkpoint / load_checkpoint
# ---------------------------------------------------------------------------
class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.cfg = TrainConfig()

    def trained(self):
        m = tiny_model()
        opt = configure_optimizer(m, lr=1e-3, weight_decay=0.1)
        g = torch.Generator().manual_seed(7)
        data = torch.randint(0, 257, (500,), generator=torch.Generator().manual_seed(0))
        for _ in range(3):
            train_step(m, opt, [get_batch(data, 4, 16, g)], 1.0)
        return m, opt, g

    def test_round_trip(self):
        m, opt, g = self.trained()
        path = self.dir / "sub" / "last.pt"
        save_checkpoint(path, model=m, optimizer=opt, generator=g, step=3, best_val=2.5, train_config=self.cfg)
        expected_batch_rand = torch.randint(0, 1000, (5,), generator=g)
        expected_global_rand = torch.rand(5)

        m2 = tiny_model(seed=99)
        opt2 = configure_optimizer(m2, lr=1e-3, weight_decay=0.1)
        g2 = torch.Generator().manual_seed(0)
        state = load_checkpoint(path, model=m2, optimizer=opt2, generator=g2)

        self.assertEqual(state["step"], 3)
        self.assertEqual(state["best_val"], 2.5)
        for (n, p1), p2 in zip(m.named_parameters(), m2.parameters()):
            self.assertTrue(torch.equal(p1, p2), n)
        for p1, p2 in zip(m.parameters(), m2.parameters()):
            s1, s2 = opt.state[p1], opt2.state[p2]
            self.assertTrue(torch.equal(s1["exp_avg"], s2["exp_avg"]))
            self.assertTrue(torch.equal(s1["exp_avg_sq"], s2["exp_avg_sq"]))
        self.assertTrue(torch.equal(torch.randint(0, 1000, (5,), generator=g2), expected_batch_rand))
        self.assertTrue(torch.equal(torch.rand(5), expected_global_rand))

    def test_file_contents(self):
        m, opt, g = self.trained()
        path = self.dir / "ckpt.pt"
        save_checkpoint(path, model=m, optimizer=opt, generator=g, step=3, best_val=2.5, train_config=self.cfg)
        state = torch.load(path, map_location="cpu", weights_only=True)  # 必须能在安全模式下读
        for key in ("model", "optimizer", "step", "best_val", "rng", "model_config", "train_config"):
            self.assertIn(key, state)
        self.assertIn("torch", state["rng"])
        self.assertIn("batches", state["rng"])
        self.assertEqual(state["model_config"]["d_model"], 32)
        self.assertEqual(state["train_config"]["max_steps"], self.cfg.max_steps)
        self.assertEqual([p.name for p in self.dir.iterdir()], ["ckpt.pt"], "不应留下临时文件")

    def test_atomic_write_keeps_old_checkpoint(self):
        m, opt, g = self.trained()
        path = self.dir / "last.pt"
        save_checkpoint(path, model=m, optimizer=opt, generator=g, step=3, best_val=2.5, train_config=self.cfg)

        def broken_save(obj, f, *args, **kwargs):
            Path(f).write_bytes(b"half-written garbage")  # 写了一半就崩了
            raise OSError("disk full")

        with mock.patch.object(torch, "save", side_effect=broken_save):
            with self.assertRaises(OSError):
                save_checkpoint(path, model=m, optimizer=opt, generator=g, step=4, best_val=2.0,
                                train_config=self.cfg)
        state = load_checkpoint(path, model=tiny_model())
        self.assertEqual(state["step"], 3, "存档失败时，原来的 checkpoint 必须完好")


# ---------------------------------------------------------------------------
# train：端到端
# ---------------------------------------------------------------------------
class TestTrain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data_dir = make_data_dir(self.root)

    def cfg(self, out, **overrides):
        base = dict(data_dir=str(self.data_dir), out_dir=str(self.root / out), device="cpu", seed=0,
                    block_size=16, n_layer=2, n_head=2, d_model=32, dropout=0.1,
                    batch_size=4, max_steps=30, warmup_steps=5, max_lr=3e-3, min_lr=3e-4,
                    eval_interval=10, eval_batches=2, log_interval=10)
        return TrainConfig(**{**base, **overrides})

    def run_quiet(self, cfg):
        with mock.patch("builtins.print"):
            return train(cfg)

    def test_history_and_learning(self):
        h = self.run_quiet(self.cfg("a"))
        self.assertEqual([s for s, _ in h["train_loss"]], list(range(1, 31)))
        self.assertEqual([s for s, _ in h["val_loss"]], [10, 20, 30])
        self.assertEqual(h["final_step"], 30)
        first = sum(l for _, l in h["train_loss"][:3]) / 3
        last = sum(l for _, l in h["train_loss"][-3:]) / 3
        self.assertLess(last, first - 1.0, "30 步之后 loss 应该明显下降")
        self.assertAlmostEqual(h["best_val"], min(v for _, v in h["val_loss"]))

    def test_output_files(self):
        cfg = self.cfg("a")
        self.run_quiet(cfg)
        out = Path(cfg.out_dir)
        lines = [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines()]
        self.assertEqual([r["step"] for r in lines], [10, 20, 30])
        for r in lines:
            for key in ("train_loss", "val_loss", "lr"):
                self.assertIn(key, r)
            expected_lr = lr_at(r["step"] - 1, max_lr=cfg.max_lr, min_lr=cfg.min_lr,
                                warmup_steps=cfg.warmup_steps, max_steps=cfg.max_steps)
            self.assertAlmostEqual(r["lr"], expected_lr)
        last = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(last["step"], 30)
        self.assertAlmostEqual(best["best_val"], min(r["val_loss"] for r in lines))

    def test_resume_matches_uninterrupted_run(self):
        full = self.cfg("full")
        self.run_quiet(full)

        broken = self.cfg("broken")
        real_step = train_module.train_step
        calls = {"n": 0}

        def crash_on_16th_call(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 16:
                raise RuntimeError("模拟训练中途崩溃")
            return real_step(*args, **kwargs)

        with mock.patch.object(train_module, "train_step", side_effect=crash_on_16th_call):
            with self.assertRaises(RuntimeError):
                self.run_quiet(broken)
        saved = torch.load(Path(broken.out_dir) / "last.pt", map_location="cpu", weights_only=True)
        self.assertEqual(saved["step"], 10, "崩溃前最后一次存档应该在第 10 步")

        h = self.run_quiet(self.cfg("broken", resume=True))
        self.assertEqual(h["train_loss"][0][0], 11, "应该从第 11 步接着训练")
        a = torch.load(Path(full.out_dir) / "last.pt", map_location="cpu", weights_only=True)
        b = torch.load(Path(broken.out_dir) / "last.pt", map_location="cpu", weights_only=True)
        for name, tensor in a["model"].items():
            self.assertTrue(torch.equal(tensor, b["model"][name]), f"{name} 与不中断的训练不一致")
        self.assertEqual(a["best_val"], b["best_val"])

    def test_resume_false_starts_over(self):
        self.run_quiet(self.cfg("a"))
        h = self.run_quiet(self.cfg("a", resume=False))
        self.assertEqual(h["train_loss"][0][0], 1)
        lines = (Path(self.root / "a") / "log.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 3, "重新开始时应清掉旧日志")

    def test_resume_without_checkpoint_starts_over(self):
        h = self.run_quiet(self.cfg("fresh", resume=True))
        self.assertEqual(h["train_loss"][0][0], 1)

    def test_gradient_accumulation_runs(self):
        h = self.run_quiet(self.cfg("acc", grad_accum_steps=2, max_steps=10, eval_interval=5))
        self.assertEqual(h["final_step"], 10)


class TestLoadTokens(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.bin"
            write_bin(path, [0, 1, 255, 256, 65])
            t = load_tokens(path)
            self.assertEqual(t.dtype, torch.int64)
            self.assertEqual(t.tolist(), [0, 1, 255, 256, 65])


if __name__ == "__main__":
    unittest.main()
