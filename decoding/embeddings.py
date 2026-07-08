"""Deterministic pseudo-embeddings, standing in for hidden states.

Real contrastive search (Su et al., 2022) measures token similarity
using the model's own hidden-state vectors, which requires an actual
neural network. Our n-gram model has no hidden states, so this module
derives a small, stable vector per vocabulary token from a hash of its
spelling. It is not a semantic embedding -- it has no notion that "cat"
and "dog" are more alike than "cat" and "bread" -- but it gives every
distinct token a fixed point in space, which is all the degeneration
penalty in ``contrastive_search.py`` actually needs: a way to tell
"this token looks like one we already used" from "this token is new".
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from typing import List, Tuple

DIM = 16


@lru_cache(maxsize=None)
def embed(token: str) -> Tuple[float, ...]:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    raw = [digest[i % len(digest)] / 255.0 for i in range(DIM)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return tuple(x / norm for x in raw)


def cosine_similarity(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b))


def max_similarity_to_context(token: str, context_tokens: List[str]) -> float:
    if not context_tokens:
        return 0.0
    emb = embed(token)
    return max(cosine_similarity(emb, embed(c)) for c in context_tokens)
