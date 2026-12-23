"""
Build the Arrax Chat corpus: question and answer turns from databricks-dolly-15k.

Source: https://huggingface.co/datasets/databricks/databricks-dolly-15k
Licence: Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0).
The 15,000 pairs were written by Databricks employees in 2023, not scraped from a
chatbot, which is why this is usable here: the text is human-written and the
licence allows reuse with attribution under the same terms.

Each example becomes one block in a fixed shape, so the model learns that a
"User:" line is followed by an "Arrax:" reply:

    User: <instruction>
    Arrax: <response>

Long answers are cut so a block fits the model's context, and the whole thing is
reduced to plain ASCII so the character vocabulary stays small.
"""

import json
import os
import unicodedata

HERE = os.path.dirname(__file__)
SRC = os.path.join(HERE, "data", "dolly.jsonl")
OUT = os.path.join(HERE, "corpus.txt")

MAX_ANSWER = 600


def clean(text):
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = " ".join(text.split())
    return text.strip()


def main():
    blocks, kept, skipped = [], 0, 0
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            q = clean(row.get("instruction", ""))
            a = clean(row.get("response", ""))
            if len(q) < 8 or len(a) < 8:
                skipped += 1
                continue
            if len(a) > MAX_ANSWER:
                a = a[:MAX_ANSWER].rsplit(" ", 1)[0] + "."
            blocks.append(f"User: {q}\nArrax: {a}\n")
            kept += 1
    text = "\n".join(blocks)
    open(OUT, "w", encoding="utf-8").write(text)
    print(f"kept {kept} pairs, skipped {skipped}")
    print(f"corpus: {len(text):,} chars, vocab {len(set(text))}, written to {OUT}")


if __name__ == "__main__":
    main()
