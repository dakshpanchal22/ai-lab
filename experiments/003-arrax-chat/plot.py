"""Draw the loss curve from a finished run's metrics.json.

Usage:
    python3 plot.py --name "Arrax Chat"

The parameter count in the title is the model's unique total, computed from the
recorded config. The training script prints a lower figure because its counter
subtracts the output head, which is the same tensor as the token embedding and is
already counted once by PyTorch; this script counts every parameter once.
"""

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def unique_params(m):
    cfg = m["config"]
    d = cfg["d_model"]
    t = cfg["block_size"]
    layers = cfg["n_layer"]
    vocab = m["vocab_size"]
    return vocab * d + t * d + layers * (12 * d * d + 9 * d) + 2 * d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics.json")
    ap.add_argument("--out", default="results/loss_curve.png")
    ap.add_argument("--name", default="Arrax", help="model name used in the title")
    args = ap.parse_args()

    m = json.load(open(args.metrics))
    hist = m["history"]
    train = [(h["step"], h["train_loss"]) for h in hist if "train_loss" in h]
    val = [(h["step"], h["val_loss"]) for h in hist if "val_loss" in h]
    vocab = m["vocab_size"]
    n = unique_params(m)

    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=170)
    fig.patch.set_facecolor("#0d0f12")
    ax.set_facecolor("#0d0f12")
    if train:
        ax.plot(*zip(*train), lw=0.7, color="#3ddc97", alpha=0.55, label="train loss (logged steps)")
    if val:
        ax.plot(*zip(*val), lw=2.0, color="#c8ff3c", marker="o", ms=3, label="val loss")
    ax.axhline(math.log(vocab), ls=":", lw=1.0, color="#6b7280",
               label=f"random guess: ln({vocab}) = {math.log(vocab):.2f}")
    ax.set_xlabel("step", color="#9aa3ad")
    ax.set_ylabel("cross-entropy, nats/char", color="#9aa3ad")
    ax.set_title(f"{args.name} — loss during training ({n:,} params)",
                 color="#e8e8e4", fontsize=11)
    ax.tick_params(colors="#9aa3ad", labelsize=8)
    for s in ax.spines.values():
        s.set_color("#2a2f37")
    ax.grid(alpha=0.12, color="#9aa3ad")
    leg = ax.legend(fontsize=8, facecolor="#0d0f12", edgecolor="#2a2f37")
    for t in leg.get_texts():
        t.set_color("#c9cdd4")
    fig.tight_layout()
    fig.savefig(args.out, facecolor=fig.get_facecolor())
    print(f"wrote {args.out} ({n:,} params)")


if __name__ == "__main__":
    main()
