"""Training: batching, LR schedule, optimizer, evaluation, checkpoints and the loop.

Checkpoints hold everything needed for a bit-exact resume: model weights, AdamW
state, the step, the best validation loss, and the global and data-sampler RNG states.
"""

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
    """All settings for one training run. ``scripts/train.py`` exposes each as a flag."""

    data_dir: str = "data"  # must contain train.bin and val.bin
    out_dir: str = "checkpoints"  # last.pt, best.pt and log.jsonl go here
    device: str = "auto"  # auto: CUDA, then MPS, then CPU
    seed: int = 1337
    # model (the vocabulary is fixed at 257)
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 6
    d_model: int = 384
    dropout: float = 0.0
    # optimization
    batch_size: int = 32  # sequences per micro-batch
    grad_accum_steps: int = 1  # micro-batches accumulated per optimizer step
    max_steps: int = 2000
    warmup_steps: int = 100
    max_lr: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0  # 0 disables clipping
    # evaluation, logging and checkpointing
    eval_interval: int = 200  # evaluate on val and save checkpoints every N steps
    eval_batches: int = 20  # batches per mid-training evaluation
    log_interval: int = 20  # print training loss every N steps
    resume: bool = False  # continue from out_dir/last.pt if it exists

    def model_config(self) -> GPTConfig:
        return GPTConfig(
            vocab_size=257,
            block_size=self.block_size,
            n_layer=self.n_layer,
            n_head=self.n_head,
            d_model=self.d_model,
            dropout=self.dropout,
        )


def pick_device(requested: str = "auto") -> str:
    """Return ``requested``, or for "auto" the first of CUDA, MPS and CPU that is available."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    """Wait for queued GPU work so wall-clock timings are accurate."""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def memory_mb(device: str) -> float | None:
    """GPU memory in MB (peak on CUDA, current driver allocation on MPS); None on CPU."""
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 1e6
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 1e6
    return None


def load_tokens(path: str | Path) -> torch.Tensor:
    """Read a little-endian uint16 token file into a 1-D int64 tensor."""
    raw = bytearray(Path(path).read_bytes())
    if len(raw) % 2:
        raise ValueError(f"{path} has an odd number of bytes; not a uint16 token file")
    if sys.byteorder != "little":
        raw[0::2], raw[1::2] = raw[1::2], raw[0::2]
    # Token ids are at most 256, so reading them as int16 never yields negatives.
    return torch.frombuffer(raw, dtype=torch.int16).to(torch.int64)


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``batch_size`` random windows and return ``(x, y)``, each ``(B, block_size)``.

    Only ``generator`` supplies randomness, so restoring its state reproduces the
    same sequence of batches.
    """
    if data.dim() != 1 or len(data) < block_size + 1:
        raise ValueError(
            f"data has {len(data)} tokens; need at least block_size + 1 = {block_size + 1}"
        )
    starts = torch.randint(0, len(data) - block_size, (batch_size,), generator=generator)
    seq = torch.stack([data[s : s + block_size + 1] for s in starts.tolist()])
    x, y = shift_for_next_token(seq)
    return x.to(device), y.to(device)


def lr_at(step: int, *, max_lr: float, min_lr: float, warmup_steps: int, max_steps: int) -> float:
    """Learning rate for 0-based ``step``: linear warmup, then cosine decay to ``min_lr``.

    The schedule is a pure function of the step, so resuming needs no scheduler state.
    """
    if not 0 <= warmup_steps <= max_steps or max_steps <= 0:
        raise ValueError("need 0 <= warmup_steps <= max_steps and max_steps > 0")
    if not 0 <= min_lr <= max_lr:
        raise ValueError("need 0 <= min_lr <= max_lr")
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def configure_optimizer(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices only.

    Group 0 holds parameters with two or more dimensions (linear weights and the
    embedding); group 1 holds biases and LayerNorm parameters with no decay.
    """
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
def evaluate(
    model: nn.Module,
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str = "cpu",
    max_batches: int | None = None,
) -> float:
    """Mean loss per token (nats) over non-overlapping windows; deterministic.

    Windows start at 0, block_size, 2 * block_size, ... so every target token is
    scored exactly once, as in the n-gram baselines. The trailing partial window is
    included unless ``max_batches`` limits the evaluation. Batches are weighted by
    their number of targets. The model's train/eval mode is restored afterwards.
    """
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
        if max_batches is None and n - last >= 2:  # trailing partial window
            x, y = shift_for_next_token(data[last:].unsqueeze(0))
            _, loss = model(x.to(device), y.to(device))
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
        if total_tokens == 0:
            raise ValueError("data is too short to evaluate")
        return total_loss / total_tokens
    finally:
        model.train(was_training)


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    micro_batches: list[tuple[torch.Tensor, torch.Tensor]],
    grad_clip: float,
) -> tuple[float, float]:
    """One optimizer update with gradient accumulation and clipping.

    Returns:
        The mean loss over micro-batches and the global gradient norm before clipping.
    """
    if not micro_batches:
        raise ValueError("micro_batches must not be empty")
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


def save_checkpoint(
    path: str | Path,
    *,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    step: int,
    best_val: float,
    train_config: TrainConfig,
) -> None:
    """Save the full training state atomically (temp file, then ``os.replace``)."""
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


def load_checkpoint(
    path: str | Path,
    *,
    model: GPT,
    optimizer: torch.optim.Optimizer | None = None,
    generator: torch.Generator | None = None,
) -> dict:
    """Restore a checkpoint saved by ``save_checkpoint`` and return its contents.

    Loads with ``weights_only=True`` so an untrusted file cannot execute code.
    """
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
    """Run the training loop and return a history dict.

    Keys: ``train_loss`` and ``val_loss`` (lists of ``(step, loss)`` for this call),
    ``best_val`` and ``final_step``. Every ``eval_interval`` steps the model is
    evaluated, ``best.pt`` is saved on improvement, ``last.pt`` is always saved, and
    a JSON line is appended to ``log.jsonl``. With ``cfg.resume`` the run continues
    from ``last.pt`` and ends with the same weights as an uninterrupted run.
    """
    device = pick_device(cfg.device)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_data = load_tokens(Path(cfg.data_dir) / "train.bin")
    val_data = load_tokens(Path(cfg.data_dir) / "val.bin")

    torch.manual_seed(cfg.seed)
    model = GPT(cfg.model_config()).to(device)
    optimizer = configure_optimizer(
        model, lr=cfg.max_lr, weight_decay=cfg.weight_decay, betas=(cfg.beta1, cfg.beta2)
    )
    generator = torch.Generator().manual_seed(cfg.seed)

    start_step, best_val = 0, float("inf")
    last_path, best_path = out / "last.pt", out / "best.pt"
    if cfg.resume and last_path.exists():
        state = load_checkpoint(last_path, model=model, optimizer=optimizer, generator=generator)
        start_step, best_val = state["step"], state["best_val"]
        print(f"Resumed from {last_path} at step {start_step}", flush=True)
    else:
        (out / "log.jsonl").unlink(missing_ok=True)  # a fresh run starts a fresh log

    history = {"train_loss": [], "val_loss": [], "best_val": best_val, "final_step": start_step}
    tokens_per_step = cfg.batch_size * cfg.grad_accum_steps * cfg.block_size
    model.train()
    sync(device)
    t0, tokens_since = time.time(), 0

    for step in range(start_step, cfg.max_steps):
        lr = lr_at(
            step,
            max_lr=cfg.max_lr,
            min_lr=cfg.min_lr,
            warmup_steps=cfg.warmup_steps,
            max_steps=cfg.max_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        micro = [
            get_batch(train_data, cfg.batch_size, cfg.block_size, generator, device)
            for _ in range(cfg.grad_accum_steps)
        ]
        loss, grad_norm = train_step(model, optimizer, micro, cfg.grad_clip)
        done = step + 1
        tokens_since += tokens_per_step
        history["train_loss"].append((done, loss))
        history["final_step"] = done

        if done % cfg.log_interval == 0 or done == cfg.max_steps:
            sync(device)
            elapsed = time.time() - t0
            tps = tokens_since / elapsed if elapsed > 0 else float("nan")
            print(
                f"step {done:6d} | loss {loss:.4f} | lr {lr:.2e} | grad norm {grad_norm:.2f} "
                f"| {tps:,.0f} tok/s",
                flush=True,
            )
            t0, tokens_since = time.time(), 0
        else:
            tps = None

        if done % cfg.eval_interval == 0 or done == cfg.max_steps:
            e0 = time.time()
            val = evaluate(
                model, val_data, cfg.block_size, cfg.batch_size, device, cfg.eval_batches
            )
            improved = val < best_val
            if improved:
                best_val = val
                save_checkpoint(
                    best_path,
                    model=model,
                    optimizer=optimizer,
                    generator=generator,
                    step=done,
                    best_val=best_val,
                    train_config=cfg,
                )
            save_checkpoint(
                last_path,
                model=model,
                optimizer=optimizer,
                generator=generator,
                step=done,
                best_val=best_val,
                train_config=cfg,
            )
            history["val_loss"].append((done, val))
            history["best_val"] = best_val
            record = {
                "step": done,
                "train_loss": loss,
                "val_loss": val,
                "lr": lr,
                "grad_norm": grad_norm,
                "tokens_per_sec": tps,
                "memory_mb": memory_mb(device),
                "tokens_seen": done * tokens_per_step,
            }
            with open(out / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            suffix = "  (best, saved best.pt)" if improved else ""
            print(f"step {done:6d} | val {val:.4f}{suffix}", flush=True)
            t0 += time.time() - e0  # exclude evaluation and saving from throughput
    return history
