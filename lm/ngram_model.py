"""A tiny, from-scratch n-gram language model.

Trained on ``lm.corpus.CORPUS``. Given the last ``order - 1`` tokens, it
returns a probability distribution over the next token, built from
observed n-gram counts with add-alpha (Laplace) smoothing so every
in-vocabulary token has a nonzero probability of being reached (needed
for sampling / beam search / contrastive search to have real options to
choose between, not just whatever the greedy path saw).

This is intentionally not a neural network: the point of this project is
the four *decoding* algorithms that sit on top of a next-token
distribution, not how that distribution is produced. Swapping this model
out for a real one (e.g. a HuggingFace ``AutoModelForCausalLM``'s
``forward()`` logits) does not require changing any decoding code --
each decoding function only depends on ``LanguageModel.next_token_probs``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .corpus import CORPUS

BOS = "<bos>"
EOS = "<eos>"


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z']+|[.]", text.lower())


@dataclass
class NGramLanguageModel:
    order: int = 3  # trigram: 2 tokens of context -> distribution over the 3rd
    alpha: float = 0.05  # Laplace smoothing strength

    vocab: List[str] = field(default_factory=list)
    _counts: Dict[Tuple[str, ...], Dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))

    @classmethod
    def train(cls, text: str = CORPUS, order: int = 3, alpha: float = 0.05) -> "NGramLanguageModel":
        model = cls(order=order, alpha=alpha)
        vocab_set = {BOS, EOS}
        for line in text.strip().splitlines():
            tokens = [BOS] * (order - 1) + tokenize(line) + [EOS]
            vocab_set.update(tokens)
            for i in range(len(tokens) - (order - 1)):
                context = tuple(tokens[i:i + order - 1])
                target = tokens[i + order - 1]
                model._counts[context][target] += 1
        model.vocab = sorted(vocab_set)
        return model

    def next_token_probs(self, context: Tuple[str, ...]) -> Dict[str, float]:
        """Return a full probability distribution over ``self.vocab`` for
        the token that follows ``context`` (the last ``order - 1`` tokens
        generated so far)."""
        ctx = tuple(context[-(self.order - 1):]) if self.order > 1 else ()
        counts = self._counts.get(ctx, {})
        total = sum(counts.values())
        v = len(self.vocab)
        probs = {}
        for token in self.vocab:
            probs[token] = (counts.get(token, 0) + self.alpha) / (total + self.alpha * v)
        return probs

    def start_context(self) -> Tuple[str, ...]:
        return tuple([BOS] * (self.order - 1))
