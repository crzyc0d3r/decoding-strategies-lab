"""Contrastive search decoding.

At each step, instead of only looking at token probability (greedy) or
sampling from it (multinomial), score the top-k candidate next tokens on
two things at once:

  score(v) = (1 - alpha) * model_confidence(v)  -  alpha * degeneration_penalty(v)

``model_confidence`` favors fluent, likely continuations (same signal
greedy uses). ``degeneration_penalty`` is the highest similarity between
candidate ``v`` and any token already generated -- picking the token
with the *highest* score therefore prefers likely tokens that don't look
like something already said, which is what keeps greedy-style decoding
from getting stuck repeating the same phrase while still staying
coherent (unlike pure random sampling, which can wander off-topic).

This follows the mechanics described in Su et al., "A Contrastive
Framework for Neural Text Generation" (2022), with pseudo-embeddings
(see ``embeddings.py``) standing in for real hidden states.
"""

from __future__ import annotations

from typing import List

from lm.ngram_model import EOS, NGramLanguageModel

from .embeddings import max_similarity_to_context


def generate(
    model: NGramLanguageModel,
    max_new_tokens: int = 20,
    top_k: int = 4,
    alpha: float = 0.6,
) -> List[str]:
    context = model.start_context()
    generated: List[str] = []

    for _ in range(max_new_tokens):
        probs = model.next_token_probs(context)
        top_candidates = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        best_token, best_score = None, float("-inf")
        for token, p in top_candidates:
            penalty = max_similarity_to_context(token, generated)
            score = (1 - alpha) * p - alpha * penalty
            if score > best_score:
                best_token, best_score = token, score

        if best_token == EOS or best_token is None:
            break
        generated.append(best_token)
        context = context + (best_token,)

    return generated
