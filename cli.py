#!/usr/bin/env python3
"""Run all four decoding strategies on the same trained model and compare.

Usage:
    python cli.py
    python cli.py --max-new-tokens 30 --beam-width 5
"""

from __future__ import annotations

import argparse

from decoding import beam_search, contrastive_search, greedy, sampling
from lm.ngram_model import NGramLanguageModel


def repetition_rate(tokens: list[str], n: int = 3) -> float:
    """Fraction of n-grams in ``tokens`` that are exact repeats of an
    earlier n-gram in the same sequence -- a simple, concrete stand-in
    for "did this decoding strategy get stuck looping"."""
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    seen, repeats = set(), 0
    for g in grams:
        if g in seen:
            repeats += 1
        seen.add(g)
    return repeats / len(grams)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-tokens", type=int, default=25)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.6, help="contrastive search degeneration weight")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    model = NGramLanguageModel.train()

    strategies = {
        "greedy": lambda: greedy.generate(model, args.max_new_tokens),
        "multinomial sampling": lambda: sampling.generate(
            model, args.max_new_tokens, temperature=args.temperature, seed=args.seed
        ),
        "beam search": lambda: beam_search.generate(model, args.max_new_tokens, beam_width=args.beam_width),
        "contrastive search": lambda: contrastive_search.generate(
            model, args.max_new_tokens, top_k=args.beam_width, alpha=args.alpha
        ),
    }

    print(f"{'strategy':<22} {'repetition_rate':>16}   generated text")
    print("-" * 90)
    for name, fn in strategies.items():
        tokens = fn()
        text = " ".join(tokens)
        rep = repetition_rate(tokens)
        print(f"{name:<22} {rep:>15.1%}   {text}")


if __name__ == "__main__":
    main()
