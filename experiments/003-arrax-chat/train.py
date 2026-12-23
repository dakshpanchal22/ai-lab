"""
Experiment 001 - training loop.

Trains the hand-written character transformer in model.py on tiny Shakespeare.

  python3 train.py --steps 6000

Everything about the run is recorded: the config, the parameter count, the loss
at every evaluation, the tokens per second, and the wall clock. The writeup only
quotes numbers that came out of this script.

Checkpointing: results/ckpt.pt is written every --ckpt-every steps and at the
end, so a run can be resumed with --resume. --max-seconds stops the run cleanly
after a time budget (used when the machine has a job time limit).
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from model import CharTransformer


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def load_data(path, val_frac=0.1):
    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.int64)
    n = int(len(ids) * (1.0 - val_frac))
    return ids[:n], ids[n:], stoi, itos


def get_batch(data, block_size, batch_size, rng, device="cpu"):
    ix = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[i : i + block_size] for i in ix])
    y = np.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


# ---------------------------------------------------------------------------
# learning rate: linear warmup, then cosine decay to 10% of the peak
# ---------------------------------------------------------------------------


def lr_at(step, total_steps, peak_lr, warmup, min_frac=0.1):
    if step < warmup:
        return peak_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, progress)
    return peak_lr * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, iters, seed=12345, device="cpu"):
    """Average loss over a fixed set of batches, so evaluations are comparable."""
    model.eval()
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(data, block_size, batch_size, rng, device)
        _, loss = model(x, y)
        total += float(loss)
    model.train()
    return total / iters


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tinyshakespeare.txt")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-iters", type=int, default=40)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--max-seconds", type=float, default=0.0, help="0 = no limit")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print("device: " + device + ((" (" + torch.cuda.get_device_name(0) + ")") if device == "cuda" else ""))
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")

    train_ids, val_ids, stoi, itos = load_data(args.data, args.val_frac)
    vocab_size = len(stoi)
    print(f"data: {len(train_ids):,} train chars, {len(val_ids):,} val chars, vocab {vocab_size}")

    model = CharTransformer(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        d_model=args.d_model,
        dropout=args.dropout,
    )
    model = model.to(device)
    print(f"params: {model.num_params():,}")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )

    state = {
        "step": 0,
        "tokens_seen": 0,
        "train_seconds": 0.0,
        "best_val": float("inf"),
        "history": [],
    }
    rng = np.random.default_rng(args.seed)

    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        state.update(ck["state"])
        rng = np.random.default_rng(ck["rng_seed"])
        rng.bit_generator.state = ck["rng_state"]
        print(f"resumed at step {state['step']} (train time so far {state['train_seconds']:.0f}s)")

    def save():
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "state": state,
                "rng_seed": args.seed,
                "rng_state": rng.bit_generator.state,
                "config": vars(args),
                "stoi": stoi,
                "itos": itos,
            },
            ckpt_path,
        )

    tokens_per_step = args.batch_size * args.block_size
    t_start = time.time()
    model.train()
    interrupted = False

    for step in range(state["step"], args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup, args.min_lr_frac)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_ids, args.block_size, args.batch_size, rng, device)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()

        state["step"] = step + 1
        state["tokens_seen"] += tokens_per_step
        elapsed = time.time() - t_start
        state["train_seconds"] += 0.0  # updated on save

        if state["step"] % args.log_every == 0 or state["step"] == 1:
            tok_s = state["tokens_seen"] / max(elapsed, 1e-9) if elapsed > 0 else 0.0
            state["history"].append(
                {"step": state["step"], "train_loss": round(float(loss.detach()), 4),
                 "lr": round(lr, 6), "grad_norm": round(float(gnorm), 3)}
            )
            print(
                f"step {state['step']:5d} | loss {float(loss.detach()):.4f} | lr {lr:.2e} | "
                f"gnorm {float(gnorm):5.2f} | {elapsed:6.1f}s | {tok_s:6.0f} tok/s",
                flush=True,
            )

        if state["step"] % args.eval_every == 0 or state["step"] == args.steps:
            val = estimate_loss(model, val_ids, args.block_size, args.batch_size, args.eval_iters, device=device)
            trn = estimate_loss(model, train_ids, args.block_size, args.batch_size, args.eval_iters, device=device)
            best = val < state["best_val"]
            if best:
                state["best_val"] = round(val, 4)
            state["history"].append(
                {"step": state["step"], "val_loss": round(val, 4),
                 "train_loss_eval": round(trn, 4), "best": best}
            )
            print(f"  eval step {state['step']:5d} | val {val:.4f} | train {trn:.4f}"
                  f"{'  <- best' if best else ''}", flush=True)

        if state["step"] % args.ckpt_every == 0:
            save()

        if args.max_seconds and (time.time() - t_start) > args.max_seconds:
            interrupted = True
            print(f"time budget reached at step {state['step']}", flush=True)
            break

    wall = time.time() - t_start
    state["train_seconds"] = round(state["train_seconds"] + wall, 1)
    save()

    metrics = {
        "config": {k: v for k, v in vars(args).items() if k != "resume"},
        "params": model.num_params(),
        "vocab_size": vocab_size,
        "train_chars": int(len(train_ids)),
        "val_chars": int(len(val_ids)),
        "steps_done": state["step"],
        "tokens_seen": state["tokens_seen"],
        "epochs_equivalent": round(state["tokens_seen"] / len(train_ids), 2),
        "train_seconds_total": state["train_seconds"],
        "tokens_per_second": round(state["tokens_seen"] / max(state["train_seconds"], 1e-9), 1),
        "best_val_loss": state["best_val"],
        "history": state["history"],
        "interrupted": interrupted,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: metrics[k] for k in
                      ("params", "steps_done", "tokens_seen", "train_seconds_total",
                       "tokens_per_second", "best_val_loss")}, indent=2))


if __name__ == "__main__":
    main()
