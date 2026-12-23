# 002 — Arrax 6: the text model, bigger

**Status:** stopped at 3,070 steps (curve still falling); it is experiment 001's bigger sibling
**Ran on:** free CPU container, 1 vCPU, 1.9 GB RAM, no GPU
**Code:** `model.py`, `train.py`, `sample.py`, `plot.py`, `prep_data.py`

## The question

If 001 was 1.8M parameters on 1 MB of Shakespeare, what does a bigger model on five times the text
do — and does the answer look like a chatbot? (It does not. That is why 003 exists.)

## What was built

- 6 blocks, 6 heads, d_model 192, **context 320**, **2,726,400 parameters**. Bigger than 001 on
  layers (4 → 6) and context (256 → 320); width stayed at 192 because d_model 224 with context 320
  was killed by the out-of-memory reaper at 1.84 GB on this 1.9 GB box.
- Corpus: tiny Shakespeare (1.12 MB) plus seven public-domain novels from Project Gutenberg, headers
  and footers stripped and reduced to plain ASCII: Alice's Adventures in Wonderland, Frankenstein,
  A Tale of Two Cities, Pride and Prejudice, Great Expectations, The Adventures of Sherlock Holmes,
  Moby Dick. **5,889,073 characters**, vocabulary 84, 5,300,165 train / 588,908 val.
- `prep_data.py` records every source URL. Everything else is the same hand-written transformer.

## What actually happened

| metric | value |
| --- | --- |
| parameters | 2,726,400 |
| steps | 3,070 (planned 7,200; stopped to build the dialogue model) |
| tokens seen | 7,859,200 (1.48 passes over the corpus) |
| training time | 3,188 s (53 min) |
| throughput | 2,466 tokens/s, one CPU core |
| final val loss | **1.6366** (step 3,000) |
| bits per character | 2.36 |

Val loss by step: 500 → 2.4525, 1000 → 2.1525, 1500 → 1.9169, 2000 → 1.7863, 2500 → 1.7028,
3000 → 1.6366.

**Against 001:** 1.6366 beats 001's 1.8519, on a corpus that is five times larger, drawn from eight
books instead of one, with an 84-character vocabulary instead of 65. It is a real improvement, not a
like-for-like one, and the two numbers should not be quoted as if the task were identical.

## What was learned

Bigger and more varied data moved the loss, and the output reads like prose rather than like one
play. It still cannot hold a conversation, because nothing in the training data was a conversation.
That observation is the whole reason for experiment 003.
