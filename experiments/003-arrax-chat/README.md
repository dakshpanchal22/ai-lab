# 003 — Arrax Chat: a dialogue model, trained from scratch

**Status:** done (stopped at 6,080 steps; the curve was still falling)
**Started:** 2026-12-23
**Ran on:** a free CPU container, 1 vCPU (Intel Xeon Platinum 8375C), 1.9 GB RAM, no GPU
**Code:** `model.py` (the model), `train.py`, `prep_chat_data.py`, `sample.py`, `plot.py`
**Chat front end:** [`/chat`](../../chat) — runs these weights in the browser

## The question

Can a small character-level transformer, written from scratch and trained only on question and
answer pairs, hold the shape of a conversation — and how far does it get from "the shape of a
conversation" to "actually answering"?

## What was built

Same from-scratch transformer as experiment 001, with no library doing the attention:

- 6 blocks, 6 heads, d_model 192, context 256, character vocabulary 96, **2,714,112 parameters**.
- Causal multi-head self-attention written by hand in `model.py`: project to q/k/v, split heads,
  `q @ kT / sqrt(d_head)`, triangular mask, softmax, weight the values, concatenate, project.
  No `nn.MultiheadAttention`, no `nn.TransformerEncoder`, no borrowed weights, no fine-tune.
- Trained with AdamW, warmup then cosine decay, dropout 0.1, gradient clipping at 1.0.
- Trained on CPU because the free GPU routes were closed on the day (see below), in 100-second
  foreground chunks with a checkpoint every 200 steps.

**Data.** `databricks-dolly-15k`, downloaded from
`https://huggingface.co/datasets/databricks/databricks-dolly-15k`.
Licence: **CC BY-SA 3.0**. The 15,000 instruction/response pairs were written by Databricks
employees in 2023, not scraped from a chatbot, which is why the licence allows reuse with
attribution. `prep_chat_data.py` keeps 14,711 pairs, cuts answers at 600 characters, strips to
plain ASCII, and formats every pair as:

```
User: <question>
Arrax: <answer>
```

That gives 5,122,966 characters and a 96-character vocabulary.

```bash
python3 prep_chat_data.py
python3 train.py --data corpus.txt --steps 8800 --batch-size 8 --block-size 256 \
  --n-layer 6 --n-head 6 --d-model 192 --dropout 0.1 --lr 8e-4 --warmup 250
```

## What actually happened

| metric | value |
| --- | --- |
| parameters | 2,714,112 |
| steps | 6,080 of a planned 8,800 |
| tokens seen | 12,451,840 (2.43 passes over the corpus) |
| training time | 4,495 s (74 min 55 s) |
| throughput | 2,770 tokens/s, one CPU core |
| final val loss | **1.4727** (step 6,000) |
| final train loss (eval batches) | 1.4816 |
| bits per character | 2.12 |

Val loss by step: 500 → 2.4263, 1000 → 2.1891, 2000 → 1.8638, 3000 → 1.6878, 4000 → 1.5875,
5000 → 1.5223, 6000 → 1.4727. Still falling when I stopped.

![loss curve](results/loss_curve.png)

### The honest test: three real exchanges

Same weights, temperature 0.8, 180 characters, unedited, including the bad ones.

**1.**
```
User: What is the capital of France?
Arrax: Thon Garlend is considered in the technical as a higher an oppolition in the single of resident the name of Chiad, or a federy where are country. The childnay modely with love bac
```

**2.**
```
User: Hello, who are you?
Arrax: Though are instruction and you would profess to the best 20 production be of the signal person?
Arrax: Some Chiad, Saan Red of Francial, Varin Industry England, The Prince, Grand
```

**3.**
```
User: How do I make a cup of tea?
Arrax: Though also an Freet developed by the world as a higher at prive of the should source, resident the name of Chiad, or a school which is a connect up to make you add buying a same
```

**What that means, plainly.** It has learned the *form* of a conversation and nothing else. The
`User:` / `Arrax:` turn structure is solid, the sentences are grammatical-looking, the punctuation
and capitals are right, and the second exchange even invents a second `Arrax:` turn. But it does
not answer anything. "The capital of France" comes back as a sentence about "Chiad" and a "federy".
It is not retrieving, it is not reasoning, and at 2.7 million parameters trained on one CPU core it
was never going to. This is a real language model producing real language, with no knowledge behind
it.

### What did not work

- **No GPU.** Colab refused twice with "cannot connect to a GPU due to usage limits in Colab" on
  his own signed-in account, and its only alternatives were paid compute units. Kaggle needs SMS
  verification. Modal wanted a password sign-in. So: CPU, 2,770 tokens/s.
- **A bigger model did not fit.** d_model 224 with context 320 was killed by the out-of-memory
  reaper at 1.84 GB on this 1.9 GB box. The 192-wide model is what the container allows.
- **The first corpus attempt used novels** (experiment 002, Arrax 6). It learned book-shaped prose
  and could not hold a conversation, which is exactly why this experiment exists.

## What was learned

1. **Turn structure is the easy part.** A few hundred steps were enough for the model to emit
   `User:` and `Arrax:` in the right places. Knowing what to say is a different problem, and it is
   the one that needs scale.
2. **Low loss on dialogue does not mean good answers.** 1.47 bits per character sounds impressive
   and produces confident nonsense, because a character-level model can be fluent without knowing
   anything. Loss measures surprise about letters, not truth.
3. **The ceiling here is compute, not architecture.** The curve was still falling at 6,080 steps. On
   a T4 for an hour this model would have seen twenty times the tokens. The notebook for that is
   `gpu_notebook.ipynb` in this folder, ready to run.
