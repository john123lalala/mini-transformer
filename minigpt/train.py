"""第 4 步参考答案：训练循环 + 断点续训。先自己写完、测试全过，再来对照。"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

from minigpt.model import GPT, GPTConfig, shift_for_next_token


@dataclass
class TrainConfig:
    data_dir: str = "data"
    out_dir: str = "checkpoints"
    device: str = "auto"
    seed: int = 1337
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 6
    d_model: int = 384
    dropout: float = 0.0
    batch_size: int = 32
    grad_accum_steps: int = 1
    max_steps: int = 2000
    warmup_steps: int = 100
    max_lr: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 200
    eval_batches: int = 20
    log_interval: int = 20
    resume: bool = False

    def model_config(self) -> GPTConfig:
        return GPTConfig(vocab_size=257, block_size=self.block_size, n_layer=self.n_layer,
                         n_head=self.n_head, d_model=self.d_model, dropout=self.dropout)


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def memory_mb(device: str) -> float | None:
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 1e6
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 1e6
    return None


def load_tokens(path: str | Path) -> torch.Tensor:
    raw = bytearray(Path(path).read_bytes())
    if len(raw) % 2:
        raise ValueError(f"{path} 的大小不是 2 的倍数，不是 uint16 token 文件")
    if sys.byteorder != "little":
        raw[0::2], raw[1::2] = raw[1::2], raw[0::2]
    return torch.frombuffer(raw, dtype=torch.int16).to(torch.int64)


def get_batch(data, batch_size, block_size, generator, device="cpu"):
    if data.dim() != 1 or len(data) < block_size + 1:
        raise ValueError(f"数据只有 {len(data)} 个 token，至少需要 block_size + 1 = {block_size + 1} 个")
    starts = torch.randint(0, len(data) - block_size, (batch_size,), generator=generator)
    seq = torch.stack([data[s : s + block_size + 1] for s in starts.tolist()])
    x, y = shift_for_next_token(seq)
    return x.to(device), y.to(device)


def lr_at(step, *, max_lr, min_lr, warmup_steps, max_steps):
    if not 0 <= warmup_steps <= max_steps or max_steps <= 0:
        raise ValueError("需要 0 <= warmup_steps <= max_steps 且 max_steps > 0")
    if not 0 <= min_lr <= max_lr:
        raise ValueError("需要 0 <= min_lr <= max_lr")
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def configure_optimizer(model, *, lr, weight_decay, betas=(0.9, 0.95)):
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


@torch.no_grad()
def evaluate(model, data, block_size, batch_size, device="cpu", max_batches=None):
    was_training = model.training
    model.eval()
    try:
        n = len(data)
        full = [s for s in range(0, n - 1, block_size) if s + block_size + 1 <= n]
        last = full[-1] + block_size if full else 0
        batches = [full[i : i + batch_size] for i in range(0, len(full), batch_size)]
        if max_batches is not None:
            batches = batches[:max_batches]

        total_loss, total_tokens = 0.0, 0
        for starts in batches:
            seq = torch.stack([data[s : s + block_size + 1] for s in starts])
            x, y = shift_for_next_token(seq)
            _, loss = model(x.to(device), y.to(device))
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
        if max_batches is None and n - last >= 2:  # 最后不满一个窗口的尾巴
            x, y = shift_for_next_token(data[last:].unsqueeze(0))
            _, loss = model(x.to(device), y.to(device))
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
        if total_tokens == 0:
            raise ValueError("数据太短，没有可以评估的 token")
        return total_loss / total_tokens
    finally:
        model.train(was_training)


def train_step(model, optimizer, micro_batches, grad_clip):
    if not micro_batches:
        raise ValueError("micro_batches 不能为空")
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for x, y in micro_batches:
        _, loss = model(x, y)
        (loss / len(micro_batches)).backward()
        total += loss.item()
    max_norm = grad_clip if grad_clip > 0 else float("inf")
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
    return total / len(micro_batches), float(grad_norm)


def save_checkpoint(path, *, model, optimizer, generator, step, best_val, train_config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = {"torch": torch.get_rng_state(), "batches": generator.get_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        rng["mps"] = torch.mps.get_rng_state()
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val": best_val,
        "rng": rng,
        "model_config": asdict(model.config),
        "train_config": asdict(train_config),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, *, model, optimizer=None, generator=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    rng = state["rng"]
    if generator is not None:
        generator.set_state(rng["batches"])
    torch.set_rng_state(rng["torch"])
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    if "mps" in rng and torch.backends.mps.is_available():
        torch.mps.set_rng_state(rng["mps"])
    return state


def train(cfg: TrainConfig) -> dict:
    device = pick_device(cfg.device)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_data = load_tokens(Path(cfg.data_dir) / "train.bin")
    val_data = load_tokens(Path(cfg.data_dir) / "val.bin")

    torch.manual_seed(cfg.seed)
    model = GPT(cfg.model_config()).to(device)
    optimizer = configure_optimizer(model, lr=cfg.max_lr, weight_decay=cfg.weight_decay,
                                    betas=(cfg.beta1, cfg.beta2))
    generator = torch.Generator().manual_seed(cfg.seed)

    start_step, best_val = 0, float("inf")
    last_path, best_path = out / "last.pt", out / "best.pt"
    if cfg.resume and last_path.exists():
        state = load_checkpoint(last_path, model=model, optimizer=optimizer, generator=generator)
        start_step, best_val = state["step"], state["best_val"]
        print(f"Resumed from {last_path} at step {start_step}", flush=True)
    else:
        (out / "log.jsonl").unlink(missing_ok=True)  # 重新开始训练时清掉旧日志

    history = {"train_loss": [], "val_loss": [], "best_val": best_val, "final_step": start_step}
    tokens_per_step = cfg.batch_size * cfg.grad_accum_steps * cfg.block_size
    model.train()
    sync(device)
    t0, tokens_since = time.time(), 0

    for step in range(start_step, cfg.max_steps):
        lr = lr_at(step, max_lr=cfg.max_lr, min_lr=cfg.min_lr,
                   warmup_steps=cfg.warmup_steps, max_steps=cfg.max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        micro = [get_batch(train_data, cfg.batch_size, cfg.block_size, generator, device)
                 for _ in range(cfg.grad_accum_steps)]
        loss, grad_norm = train_step(model, optimizer, micro, cfg.grad_clip)
        done = step + 1
        tokens_since += tokens_per_step
        history["train_loss"].append((done, loss))
        history["final_step"] = done

        if done % cfg.log_interval == 0 or done == cfg.max_steps:
            sync(device)
            elapsed = time.time() - t0
            tps = tokens_since / elapsed if elapsed > 0 else float("nan")
            print(f"step {done:6d} | loss {loss:.4f} | lr {lr:.2e} | grad norm {grad_norm:.2f} | {tps:,.0f} tok/s",
                  flush=True)
            t0, tokens_since = time.time(), 0
        else:
            tps = None

        if done % cfg.eval_interval == 0 or done == cfg.max_steps:
            e0 = time.time()
            val = evaluate(model, val_data, cfg.block_size, cfg.batch_size, device, cfg.eval_batches)
            improved = val < best_val
            if improved:
                best_val = val
                save_checkpoint(best_path, model=model, optimizer=optimizer, generator=generator,
                                step=done, best_val=best_val, train_config=cfg)
            save_checkpoint(last_path, model=model, optimizer=optimizer, generator=generator,
                            step=done, best_val=best_val, train_config=cfg)
            history["val_loss"].append((done, val))
            history["best_val"] = best_val
            record = {"step": done, "train_loss": loss, "val_loss": val, "lr": lr,
                      "grad_norm": grad_norm, "tokens_per_sec": tps, "memory_mb": memory_mb(device),
                      "tokens_seen": done * tokens_per_step}
            with open(out / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            print(f"step {done:6d} | val {val:.4f}" + ("  (best, saved best.pt)" if improved else ""), flush=True)
            t0 += time.time() - e0  # 评估和存档的时间不算进训练速度
    return history
