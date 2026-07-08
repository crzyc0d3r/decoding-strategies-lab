"""Greedy decoding: always take the single highest-probability next token.

Simple and fast, but has no way to recover from a locally-optimal choice
that leads into a repetitive loop -- once the model's most likely
continuation of "the cat sat on the mat and the cat" is "sat" again, it
will keep being the most likely token forever.
"""

from __future__ import annotations

from typing import List

from lm.ngram_model import EOS, NGramLanguageModel


def generate(model: NGramLanguageModel, max_new_tokens: int = 20) -> List[str]:
    context = model.start_context()
    generated: List[str] = []
    for _ in range(max_new_tokens):
        probs = model.next_token_probs(context)
        token = max(probs, key=probs.get)
        if token == EOS:
            break
        generated.append(token)
        context = context + (token,)
    return generated
