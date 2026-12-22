#!/usr/bin/env python3
"""
Skeleton for an AI Lab experiment.

Copy this folder to experiments/NNN-short-name/, write the question into README.md
before touching this file, then fill in the three TODO blocks.

The contract every experiment keeps:
  * runs from its own folder with no arguments
  * writes its real numbers to results/metrics.json
  * prints a short summary of what it did and what came out

Usage:
  python3 run.py            # run and record
  python3 run.py --help
"""

import argparse
import json
import os
import time


def build(args):
    """TODO 1: construct whatever the experiment needs (data, model, prompt set...)."""
    raise NotImplementedError("build() is not implemented yet")


def run(thing, args):
    """TODO 2: do the work and return the metrics this experiment is judged on."""
    raise NotImplementedError("run() is not implemented yet")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="results", help="where metrics.json is written")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    thing = build(args)
    metrics = run(thing, args)

    metrics["wall_clock_s"] = round(time.time() - t0, 1)
    metrics["seed"] = args.seed

    out = os.path.join(args.out_dir, "metrics.json")
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"\nwrote {out}")
    # TODO 3: put the headline numbers into README.md, with the command above them.


if __name__ == "__main__":
    main()
