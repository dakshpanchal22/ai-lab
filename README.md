# AI Lab

A public log of AI experiments by [Daksh Panchal](https://github.com/dakshpanchal22).

Every experiment asks one question, gets built, gets actually run, and is written up with the
real numbers from that run — including what did not work. Nothing here is a copied benchmark,
a screenshot of someone else's result, or a metric I have not seen in my own output.

The front door of the log is the page in this repo: `index.html`, served with GitHub Pages.

---

## The house format

Every experiment folder follows the same shape, so the log reads like a notebook instead of a
scrapbook. Each `README.md` in an experiment folder has exactly these sections:

1. **The question** — one sentence, answerable, written *before* the code.
2. **What was built** — the idea, the shape of the code, the data used, and the exact command
   that reproduces the run.
3. **What actually happened** — real numbers from the run: losses, timings, sample outputs, a
   curve. Failures are included; a run that did not work is a result.
4. **What was learned** — what I understand now that I did not before, and what I would do
   differently next time.

Two rules that keep the log honest:

- **No number without a run.** If it is in the writeup, the command that produced it is in the
  same folder, and the raw output is saved under `results/`.
- **No result without a date and a config.** Every writeup records the date, the machine and the
  full config of the run, so a reader can tell what the number actually measures.

---

## Layout

```
ai-lab/
├── index.html                    # the log page (GitHub Pages root)
├── experiments/
│   ├── _template/                # copy this to start experiment NNN
│   │   ├── README.md             # the four-section writeup skeleton
│   │   ├── run.py                # runnable skeleton that writes results/metrics.json
│   │   └── results/              # raw output: metrics, logs, plots
│   └── 001-arrax-5-1/            # done: the Arrax 5.1 writeup, code, weights
│       ├── README.md
│       ├── model.py              # the transformer, attention written by hand
│       ├── train.py  sample.py  plot.py
│       └── results/              # loss curve, metrics, samples, weights
```

Each experiment is self-contained: its own folder, its own README, its own `results/`.
Nothing is shared between experiments except this README's conventions.

---

## Running an experiment (Ubuntu)

Everything here is meant to run on a normal Ubuntu laptop with Python 3.10 or newer and no GPU.

```bash
# 1. clone
git clone https://github.com/dakshpanchal22/ai-lab.git
cd ai-lab

# 2. one virtual environment for the whole repo (kept out of git)
sudo apt update && sudo apt install -y python3-venv python3-pip   # once, if not already installed
python3 -m venv .venv
source .venv/bin/activate

# 3. run a specific experiment - each folder says what it needs
cd experiments/001-arrax-5-1
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 train.py --steps 1600 --batch-size 16 --block-size 256 \
  --n-layer 4 --n-head 6 --d-model 192 --dropout 0.1 --lr 1e-3 --warmup 150
python3 plot.py && python3 sample.py --prompt "ROMEO:"
```

Notes:

- `.venv/` and `results/` scratch files are gitignored; only the numbers worth keeping are
  committed (usually `results/metrics.json` and `results/loss_curve.png`).
- Every experiment folder must be runnable from inside its own directory with no arguments.
  If it needs a dataset, the folder's README says where to get it and where to put it.
- Prefer CPU-only code. If something genuinely needs a GPU, the writeup says so.

---

## Adding an experiment

```bash
cd experiments
cp -r _template 00N-short-name        # pick the next number
cd 00N-short-name
# write the question in README.md FIRST, then the code, then run it
```

Then add one row to `index.html` in the same shape as the existing entries, and change its
status chip from `queued` to `in progress` to `done`.

---

## Viewing the page locally

```bash
cd ai-lab
python3 -m http.server 8000      # then open http://localhost:8000
```

## The page runs the model itself

`demo.js` is a small JavaScript inference engine that loads the exported weights
(`results/arrax-5.1.bin`, 3.6 MB of float16) and runs Arrax 5.1 in the browser, so
the prompt box on the page is real: no server, no API key, no cost. Re-export the
weights after training with `python3 export_web.py`.

## License

Code is MIT. The writeups and the recorded results are mine — read them, cite them, don't
present them as your own work.
