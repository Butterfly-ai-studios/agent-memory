"""Local hashing embedder (same idea as my rag-docs-qa project).

Words and word-pairs are counted into a 256-dimension vector and the
vector is normalised, so cosine similarity becomes a dot product.
Unsigned counts are used on purpose: signed hashing cancels common
words against each other and makes recall rankings noisy, which the
tests in this repo will catch immediately. No API key, fully
deterministic - good enough to demonstrate semantic recall and to test
it. A production system swaps this one class for a real embedding
model; nothing else in the project changes.
"""
from __future__ import annotations

import hashlib
import math
import re

DIM = 256


def _bucket(gram: str) -> int:
    return int.from_bytes(hashlib.md5(gram.encode()).digest()[:2], "little") % DIM


def _stem(word: str) -> str:
    # Crude singularisation: "invoices" and "invoice" must meet in the
    # same bucket or recall misses obvious matches.
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    words = [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower())]
    for word in words:
        vec[_bucket(word)] += 2.0          # single words carry the meaning
    for i in range(len(words) - 1):
        vec[_bucket(" ".join(words[i:i + 2]))] += 0.5
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # both sides are normalised
