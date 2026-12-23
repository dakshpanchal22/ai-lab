"""
Build the Arrax 6 corpus: tiny Shakespeare plus seven public-domain novels.

Sources (all public domain, downloaded from Project Gutenberg):
  tiny Shakespeare   https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
  pg11   Alice's Adventures in Wonderland, Lewis Carroll
  pg84   Frankenstein, Mary Shelley
  pg98   A Tale of Two Cities, Charles Dickens
  pg1342 Pride and Prejudice, Jane Austen
  pg1400 Great Expectations, Charles Dickens
  pg1661 The Adventures of Sherlock Holmes, Arthur Conan Doyle
  pg2701 Moby Dick, Herman Melville

The Gutenberg header and footer are stripped, text is reduced to a plain ASCII
character set so the vocabulary stays small, and the pieces are joined with a
clear separator so the model can tell them apart.
"""

import os
import re
import unicodedata

DATA = os.path.join(os.path.dirname(__file__), "data")
OUT = os.path.join(os.path.dirname(__file__), "corpus.txt")
SHAKESPEARE = os.path.join(os.path.dirname(__file__), "..", "001-arrax-5-1", "tinyshakespeare.txt")

TITLES = {
    "pg11.txt": "Alice's Adventures in Wonderland (Carroll)",
    "pg84.txt": "Frankenstein (Shelley)",
    "pg98.txt": "A Tale of Two Cities (Dickens)",
    "pg1342.txt": "Pride and Prejudice (Austen)",
    "pg1400.txt": "Great Expectations (Dickens)",
    "pg1661.txt": "The Adventures of Sherlock Holmes (Doyle)",
    "pg2701.txt": "Moby Dick (Melville)",
}

START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)


def clean(text):
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main():
    parts = []
    if os.path.exists(SHAKESPEARE):
        sh = clean(open(SHAKESPEARE, encoding="utf-8", errors="ignore").read())
        parts.append(sh)
        print(f"  tinyshakespeare            {len(sh):9,d} chars")
    for fn, title in sorted(TITLES.items()):
        raw = open(os.path.join(DATA, fn), encoding="utf-8", errors="ignore").read()
        m1, m2 = START.search(raw), END.search(raw)
        body = raw[m1.end(): m2.start()] if (m1 and m2) else raw
        body = clean(body)
        parts.append(body)
        print(f"  {fn:10s} {title[:34]:36s} {len(body):9,d} chars")
    text = "\n\n".join(parts)
    open(OUT, "w", encoding="utf-8").write(text)
    print(f"\ncorpus: {len(text):,} chars, vocab {len(set(text))}, written to {OUT}")


if __name__ == "__main__":
    main()
