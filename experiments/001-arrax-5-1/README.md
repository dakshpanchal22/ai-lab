# 001 — Arrax 5.1: a character-level transformer, written from scratch

**Status:** done
**Started:** 2026-12-22
**Ran on:** a single free CPU container: 1 vCPU (Intel Xeon Platinum 8375C), 1.9 GB RAM, no GPU, Python 3.10, PyTorch 2.14.1+cpu
**Code:** `model.py` (the model), `train.py` (training loop), `sample.py` (generation), `plot.py` (the curve)
**Command:** `python3 train.py --steps 1600 --batch-size 16 --block-size 256 --n-layer 4 --n-head 6 --d-model 192 --dropout 0.1 --lr 1e-3 --warmup 150`

## The question

Can a 1.8-million-parameter character-level transformer, with the attention written out by hand
rather than called from a library, learn real structure from one megabyte of Shakespeare when it
is trained on a single CPU core — and what does "learned" look like at that size?

## What was built

**Arrax 5.1** is a decoder-only character-level transformer language model. It is small on purpose:
the whole point is that every piece is visible.

- 1,825,920 parameters, 4 transformer blocks, 6 attention heads, d_model 192, context length 256.
- Token embeddings plus learned positional embeddings, weight-tied output head.
- Pre-LayerNorm blocks: causal multi-head self-attention with a residual, then a GELU MLP with a
  residual.
- The attention is written out by hand in `model.py`: project to q/k/v, split into heads, score
  `q @ kᵀ / sqrt(d_head)`, apply a lower-triangular mask, softmax, weight the values, concatenate,
  project. No `nn.MultiheadAttention`, no `nn.TransformerEncoder`.
- AdamW (weight decay 0.01 on matrices only), linear warmup for 150 steps then cosine decay to 10%
  of the peak, gradient clipping at 1.0, dropout 0.1.
- Data: tiny Shakespeare (Karpathy's char-rnn copy), 1,115,394 characters, split 90/10, character
  vocabulary of 65. No tokenizer, no pretrained anything.

The weights are exported to float16 (`results/arrax-5.1.bin`, 3.6 MB) and `demo.js`
re-implements the forward pass in JavaScript, so the prompt box on the log page runs the real
model in the browser with no server behind it. `export_web.py` writes the blob; the JS logits were
checked against the PyTorch model on the same prompt and agree to float16 precision.

Training command, exactly as run:

```bash
python3 train.py --steps 1600 --batch-size 16 --block-size 256 --n-layer 4 --n-head 6 \
  --d-model 192 --dropout 0.1 --lr 1e-3 --warmup 150 --eval-every 100 --eval-iters 30
```

## What actually happened

The run finished: 1600 steps, 6,553,600 tokens (6.5 passes over the training text), 1,855 seconds
of wall clock (30 min 55 s), 3,533 tokens per second on one CPU core.

| metric | value |
| --- | --- |
| parameters | 1,825,920 |
| steps | 1,600 |
| tokens seen | 6,553,600 (6.52 epochs) |
| wall clock | 1,855 s (30 min 55 s) |
| throughput | 3,533 tokens/s, one CPU core |
| final train loss (eval batches) | 1.6785 |
| final val loss | **1.8519** |
| bits per character | 2.67 |
| random guess (uniform over 65 chars) | 4.174 |

![loss curve](results/loss_curve.png)

Val loss by step: 200 → 2.4737, 400 → 2.3968, 600 → 2.2054, 800 → 2.0605, 1000 → 1.9819,
1200 → 1.9129, 1400 → 1.8743, 1600 → 1.8519.

**The curve had not flattened.** It was still dropping about 0.015 per 100 steps when the run ended.
This is a compute-limited run, not a converged one, and that is the main thing the numbers say.

### Samples

All three from the same prompt `ROMEO:`, same seed, 500 characters, only the temperature changes.
Verbatim from `results/samples.json`.

**Temperature 0.5**

```
ROMEO:
And you parter and hart be the comert in mine.

LEONTES:
The the fach they shater the from the the counter
And shill her prove the the the never my heart:
The sir, for let should so the the deeds the may mine
The sent the heart for the sen the heart of dong,
The so the is prease of of the befece:
And to the upon of the the comport be the to by seee
The heart sold be of man the see to such seath,
And she be the did of have of Edward of wash comer these
And not letter of the of the did to prose o
```

**Temperature 0.8**

```
ROMEO:
And you partle and hart, deturing the she if flater,
The leady did shouldy thit rether crost and him.

ISABELLLA:
What repine, where so life my to Callaul frie;
In father to to dest the the deeds be tone might
But so man's a the look heard be a them eyals
and for be grovect? Marry to be. My my y:
I would shauld not the to him.

MINABELLA:
That see as that us sold.

DUKE OF OF YORK:
You know, and not she reped I lards, and be but bilet
what comn of carry of deather be fatend the this he move
The
```

**Temperature 1.2**

```
ROMEO:
HeaNe whib?
ERVI:
My haved, us comfor in mife: this,
Theese day, furh they priter them crost; him but you mee,
shis cher pirveide that think must youl tulan.
Fiirstons let, brother it go you bed;
Pracmnie is good ye, my will the lood graze not. the
comblenain feather:
My creel noteto be. nowfece: for!
Hat I und not fall'd him.

MINABELLA:
That seer vaten!

HONRY BOLIS:
And theree.

YBRUTER:
Maday, tis more.

ANDUETANUS:
'Tis Ell bives; and comn, hols swell doondest by be I
The pard met move him
```

**How good is it, plainly.** It has learned the shape of the data: speaker labels in capitals, a
blank line between speeches, line breaks where a verse line ends, punctuation in the right places,
"ROMEO", "DUKE OF YORK", "LEONTES", "Marry", "Marry to be" sitting where real words sit. It has not
learned the vocabulary. Most content words are invented ("parter", "comert", "shill", "reped"),
and at temperature 1.2 it starts inventing speakers too ("YBRUTER", "ANDUETANUS"). That is exactly
what a 1.8M-parameter model sees after 6.5 epochs: form yes, words not yet.

The three temperatures behave as they should. 0.5 is safe and repetitive ("the the the"). 0.8 is
the most readable. 1.2 falls apart at the word level but keeps the dramatic structure.

### What did not work

- **The first model did not fit.** 6 layers at d_model 192 with batch 16 and context 256 was killed
  by the out-of-memory reaper on this 1.9 GB box, sometimes after a single step. 4 layers fit; 6
  layers at d_model 160 also fit but ran slower (2,222 tokens/s against 2,424). The final choice
  was 4 layers at 192.
- **Smaller batches are slower here, not faster.** Batch 8 at context 256 ran at 1,463 tokens/s and
  batch 12 at context 192 at 1,661, against 3,533 at batch 16 and context 256. On one core the
  matrix multiplies only get efficient at a decent batch size.
- **A 4.8M-parameter version was tested and rejected.** 6 layers at d_model 256 managed 1,378
  tokens/s, so the same 30 minutes would have bought it 2.9 million tokens. Fewer tokens for more
  parameters is the wrong trade at this budget.
- **A first attempt at the sampling script crashed** on an inverted character map; the checkpoint
  stored the character→id map and the script tried to invert it wrongly. Fixed, and the samples
  above come from the fixed script.
- **No GPU was available for free.** Modal wanted a password sign-in, Kaggle gates notebook runs
  behind SMS verification, and Hugging Face blocked the signup page from this network twice. So the
  training ran on a free CPU container. That is the honest constraint behind the numbers above.

## What was learned

1. **The machinery is the easy part; the compute is the wall.** Writing causal multi-head attention
   by hand takes an afternoon. Getting a loss curve to go where you want it takes hardware, and the
   gap between 6.5 million tokens and the 300 million a model like this would normally see is the
   whole story of the final quality.
2. **Loss and samples move on different clocks.** At val 2.2 the samples were noise. At 1.95 they
   had speakers and line breaks. At 1.85 they have rhythm and punctuation but not vocabulary.
   Watching only the number would have hidden all of that.
3. **Temperature is a dial on confidence, not on creativity.** Same weights, same seed, same prompt:
   at 0.5 the model repeats the most likely token until it gets stuck, at 1.2 it invents characters
   rather than sentences. The useful range for this model is narrow.
4. **A small model overfits late, not early.** Train loss (1.68) sits 0.17 below val (1.85) at the
   end, and the gap was still widening. With 6.5 passes over 1 MB of text there is not much to
   memorise yet.

Next, if this gets another run: a GPU and 10 to 20 times the tokens, which the curve says is worth
more than any change to the architecture at this size.
