"""
Experiment 001 - sampling from a trained Arrax checkpoint.

Generates from the same prompt at three temperatures so the difference between
them is visible and comparable: same model, same seed, only the temperature
changes.

  python3 sample.py --ckpt results/ckpt.pt --prompt "ROMEO:" --tokens 500
"""

import argparse
import json
import os

import torch

from model import CharTransformer


def load(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = CharTransformer(
        vocab_size=len(ck["stoi"]),
        block_size=cfg["block_size"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        d_model=cfg["d_model"],
        dropout=0.0,  # dropout is a training-time thing
    )
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/ckpt.pt")
    ap.add_argument("--prompt", default="\n")
    ap.add_argument("--tokens", type=int, default=500)
    ap.add_argument("--temps", default="0.5,0.8,1.2")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--out", default="results/samples.json")
    args = ap.parse_args()

    model, ck = load(args.ckpt)
    stoi = ck["stoi"]
    itos = {i: c for c, i in stoi.items()}  # invert the char->id map

    known = "".join(sorted(stoi))
    prompt = "".join(c for c in args.prompt if c in stoi) or "\n"
    idx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long)

    out = {"prompt": prompt, "tokens": args.tokens, "checkpoint_step": ck["state"]["step"],
           "samples": {}}
    for temp in [float(t) for t in args.temps.split(",")]:
        # same seed for every temperature: the only thing that changes is the temperature
        gen = torch.Generator().manual_seed(args.seed)
        ids = model.generate(idx.clone(), args.tokens, temperature=temp, generator=gen)
        text = "".join(itos[int(i)] for i in ids[0])
        out["samples"][str(temp)] = text
        print(f"===== temperature {temp} =====")
        print(text)
        print()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
