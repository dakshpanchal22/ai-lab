"""Draw the loss curve from a finished run's metrics.json."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(metrics_path="results/metrics.json", out="results/loss_curve.png"):
    m = json.load(open(metrics_path))
    hist = m["history"]
    train = [(h["step"], h["train_loss"]) for h in hist if "train_loss" in h]
    val = [(h["step"], h["val_loss"]) for h in hist if "val_loss" in h]
    vocab = m["vocab_size"]
    import math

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
    ax.set_title(f"Arrax 5.1 — loss during training ({m['params']:,} params)",
                 color="#e8e8e4", fontsize=11)
    ax.tick_params(colors="#9aa3ad", labelsize=8)
    for s in ax.spines.values():
        s.set_color("#2a2f37")
    ax.grid(alpha=0.12, color="#9aa3ad")
    leg = ax.legend(fontsize=8, facecolor="#0d0f12", edgecolor="#2a2f37")
    for t in leg.get_texts():
        t.set_color("#c9cdd4")
    fig.tight_layout()
    fig.savefig(out, facecolor=fig.get_facecolor())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
