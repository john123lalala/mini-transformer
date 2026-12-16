#!/usr/bin/env python3
"""Train the GPT on the TinyStories tokens built in step 1.

Run from the project root after step 4's tests pass:

    python3 scripts/train.py --quick          # ~200 steps smoke test, a few minutes
    python3 scripts/train.py                  # full run with the defaults below
    python3 scripts/train.py --resume         # continue from checkpoints/last.pt

Every TrainConfig field is a flag, e.g. --max-steps 4000 --batch-size 16 --device cpu.
Ctrl+C is safe: training restarts from the last saved checkpoint with --resume.

When training finishes, the best checkpoint (lowest val loss) is evaluated on the
WHOLE val set and compared with the n-gram baselines from data/meta.json.
The test set is not touched here; it is used once, at the very end of step 5.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minigpt.model import GPT  # noqa: E402
from minigpt.train import (  # noqa: E402
    TrainConfig,
    evaluate,
    load_checkpoint,
    load_tokens,
    pick_device,
    train,
)

QUICK = dict(max_steps=200, warmup_steps=20, eval_interval=50, eval_batches=10, log_interval=10)


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--quick", action="store_true", help="short smoke-test run: " + str(QUICK))
    for f in fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in (bool, "bool"):
            p.add_argument(flag, action="store_true", default=f.default)
        else:
            kind = {"int": int, "float": float, "str": str}.get(str(f.type), type(f.default))
            p.add_argument(flag, type=kind, default=f.default, help=f"default: {f.default}")
    args = vars(p.parse_args())
    quick = args.pop("quick")
    cfg = TrainConfig(**args)
    if quick:
        for k, v in QUICK.items():
            setattr(cfg, k, v)
    return cfg


def final_report(cfg: TrainConfig) -> None:
    out = Path(cfg.out_dir)
    best_path = out / "best.pt"
    if not best_path.exists():
        print("No best.pt found; skipping the final evaluation.")
        return
    device = pick_device(cfg.device)
    model = GPT(cfg.model_config()).to(device)
    state = load_checkpoint(best_path, model=model)
    val = load_tokens(Path(cfg.data_dir) / "val.bin")
    print(
        f"\nEvaluating best.pt (step {state['step']}) on the whole val set ({len(val):,} tokens) ..."
    )
    nll = evaluate(model, val, cfg.block_size, cfg.batch_size, device)

    rows = {"GPT (best.pt)": nll}
    meta_path = Path(cfg.data_dir) / "meta.json"
    if meta_path.exists():
        base = json.loads(meta_path.read_text())["baselines_val_nats_per_token"]
        rows = {
            "uniform": base["uniform"],
            "unigram": base["unigram"],
            "bigram": base["bigram"],
            **rows,
        }
    print("  model            nats/token  bits/token  perplexity")
    for name, v in rows.items():
        print(f"  {name:15s}  {v:10.4f}  {v / math.log(2):10.4f}  {math.exp(v):10.2f}")

    summary = {
        "best_step": state["step"],
        "val_nats_per_token": nll,
        "val_bits_per_token": nll / math.log(2),
        "baselines": {k: v for k, v in rows.items() if k != "GPT (best.pt)"},
        "train_config": state["train_config"],
        "num_params": model.num_params(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out / 'summary.json'}")


def main() -> None:
    cfg = parse_args()
    for name in ("train.bin", "val.bin"):
        if not (Path(cfg.data_dir) / name).exists():
            raise SystemExit(
                f"{Path(cfg.data_dir) / name} not found. Run: python3 scripts/prepare_data.py"
            )
    print(f"Device: {pick_device(cfg.device)}")
    print(f"Config: {cfg}\n")
    try:
        history = train(cfg)
    except KeyboardInterrupt:
        print(
            f"\nInterrupted. The last checkpoint is {Path(cfg.out_dir) / 'last.pt'}; "
            "continue with: python3 scripts/train.py --resume (plus the same flags)"
        )
        raise SystemExit(130) from None
    print(
        f"\nFinished at step {history['final_step']}; best val loss during training {history['best_val']:.4f}"
    )
    final_report(cfg)


if __name__ == "__main__":
    main()
