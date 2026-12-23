"""Export Arrax 5.1 to a flat fp16 blob the browser can run (see demo.js)."""

import json

import numpy as np
import torch

ck = torch.load("results/arrax-5.1.pt", map_location="cpu", weights_only=False)
sd = ck["model"]
cfg = ck["config"]
L = cfg["n_layer"]

names = ["tok_emb.weight", "pos_emb.weight"]
for l in range(L):
    for k in ("ln1.weight", "ln1.bias", "attn.wq.weight", "attn.wk.weight",
              "attn.wv.weight", "attn.wo.weight", "ln2.weight", "ln2.bias",
              "mlp.fc.weight", "mlp.fc.bias", "mlp.proj.weight", "mlp.proj.bias"):
        names.append(f"blocks.{l}.{k}")
names += ["ln_f.weight", "ln_f.bias"]

blobs, shapes = [], []
for n in names:
    w = sd[n].detach().cpu().numpy().astype(np.float16)
    blobs.append(w.tobytes())
    shapes.append({"name": n, "shape": list(w.shape)})

open("results/arrax-5.1.bin", "wb").write(b"".join(blobs))
meta = {
    "name": "Arrax 5.1",
    "block_size": cfg["block_size"],
    "n_layer": L,
    "n_head": cfg["n_head"],
    "d_model": cfg["d_model"],
    "d_head": cfg["d_model"] // cfg["n_head"],
    "vocab_size": len(ck["stoi"]),
    "tensors": shapes,
    "itos": {str(k): v for k, v in sorted({i: c for c, i in ck["stoi"].items()}.items())},
}
open("results/arrax-5.1.json", "w").write(json.dumps(meta))
print("wrote results/arrax-5.1.bin", sum(len(b) for b in blobs), "bytes;", len(names), "tensors")
