"""Beam search decoding.

Greedy/sampling decoding only ever know the next-step probabilities --
they can't see that a slightly-less-likely first token might lead to a
much more likely sequence overall, because computing the true
highest-probability full sequence would require knowing every future
conditional probability up front.

Beam search approximates that global optimization cheaply: at each step,
keep the top ``beam_width`` partial sequences (by cumulative
log-probability) instead of just one, expand every beam by one token,
and prune back down to the top ``beam_width`` again. This explores
alternatives that a single greedy path would have discarded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

from lm.ngram_model import EOS, NGramLanguageModel


@dataclass
class Beam:
    tokens: Tuple[str, ...] = field(default_factory=tuple)
    log_prob: float = 0.0
    finished: bool = False


def generate(model: NGramLanguageModel, max_new_tokens: int = 20, beam_width: int = 4) -> List[str]:
    beams = [Beam()]

    for _ in range(max_new_tokens):
        if all(b.finished for b in beams):
            break

        candidates: List[Beam] = []
        for beam in beams:
            if beam.finished:
                candidates.append(beam)
                continue
            context = model.start_context() + beam.tokens
            probs = model.next_token_probs(context)
            # Only expand into the top few next-token candidates per beam
            # (a real system would do this too -- expanding into the
            # full vocabulary from every beam is wasteful).
            top_next = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:beam_width]
            for token, p in top_next:
                if token == EOS:
                    candidates.append(Beam(beam.tokens, beam.log_prob + math.log(max(p, 1e-12)), finished=True))
                else:
                    candidates.append(Beam(beam.tokens + (token,), beam.log_prob + math.log(max(p, 1e-12))))

        # Prune back down to the top beam_width candidates by cumulative
        # log-probability -- this is the step that lets a beam starting
        # with a less-probable token survive if it's heading somewhere
        # better overall.
        beams = sorted(candidates, key=lambda b: b.log_prob, reverse=True)[:beam_width]

    best = max(beams, key=lambda b: b.log_prob)
    return list(best.tokens)
