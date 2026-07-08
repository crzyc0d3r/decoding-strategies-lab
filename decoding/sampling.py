"""Multinomial sampling decoding, with a temperature parameter.

Instead of always taking the top token, sample from the model's
probability distribution. Temperature reshapes that distribution before
sampling: T < 1 sharpens it (closer to greedy), T > 1 flattens it (more
random/diverse, but more likely to wander off-topic). T = 1 samples from
the model's distribution unmodified.
"""

from __future__ import annotations

import random
from typing import List, Optional

from lm.ngram_model import EOS, NGramLanguageModel


def _apply_temperature(probs: dict, temperature: float) -> dict:
    if temperature == 1.0:
        return probs
    # Reweight in log-space (equivalent to raising each probability to
    # the power 1/temperature) then renormalize.
    adjusted = {tok: p ** (1.0 / max(temperature, 1e-6)) for tok, p in probs.items()}
    total = sum(adjusted.values())
    return {tok: p / total for tok, p in adjusted.items()}


def generate(
    model: NGramLanguageModel,
    max_new_tokens: int = 20,
    temperature: float = 1.0,
    seed: Optional[int] = None,
) -> List[str]:
    rng = random.Random(seed)
    context = model.start_context()
    generated: List[str] = []
    for _ in range(max_new_tokens):
        probs = _apply_temperature(model.next_token_probs(context), temperature)
        tokens, weights = zip(*probs.items())
        token = rng.choices(tokens, weights=weights, k=1)[0]
        if token == EOS:
            break
        generated.append(token)
        context = context + (token,)
    return generated
