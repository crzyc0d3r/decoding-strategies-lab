# decoding-strategies-lab

Four text-generation decoding strategies -- greedy, multinomial sampling,
beam search, and contrastive search -- implemented from scratch on top of
a tiny trained n-gram language model, so the algorithms themselves (not
a large neural network) are what's on display.

## Why

Every autoregressive text generator faces the same problem at each step:
the model gives you a probability distribution over the next token, but
*how* you turn that distribution into an actual choice is a separate
decision with real tradeoffs:

- **Greedy** -- always take the single most likely token. Fast and
  deterministic, but easily gets stuck in a repetition loop once a
  phrase becomes locally self-reinforcing.
- **Multinomial sampling** -- sample from the distribution instead,
  controlled by a **temperature** parameter that sharpens (T<1) or
  flattens (T>1) it before sampling. Avoids loops, but can wander into
  incoherent territory.
- **Beam search** -- track the top-`k` partial sequences by cumulative
  log-probability at every step instead of committing to one path, since
  maximizing true sequence probability would require knowing future
  conditional probabilities that aren't available at decode time. Good
  for tasks like translation where there's a well-defined "best" output.
- **Contrastive search** -- score candidate tokens on both model
  confidence *and* a degeneration penalty (how similar a candidate is to
  what's already been generated), balancing fluency against diversity.
  Effective at avoiding both greedy's repetition and sampling's
  incoherence, especially for longer generations.

This project implements all four against a shared, minimal `NGramLanguageModel`
(trained on a small deliberately-repetitive built-in corpus, so greedy's
looping failure mode is actually visible without needing a real LLM) so
they can be compared side by side.

## How it works

```mermaid
flowchart LR
    Corpus[lm/corpus.py] --> Model[lm/ngram_model.py<br/>NGramLanguageModel]

    Model --> Greedy[decoding/greedy.py]
    Model --> Sampling[decoding/sampling.py]
    Model --> Beam[decoding/beam_search.py]
    Model --> Contrastive[decoding/contrastive_search.py]

    Embed[decoding/embeddings.py<br/>pseudo-embeddings] --> Contrastive

    Greedy --> CLI[cli.py]
    Sampling --> CLI
    Beam --> CLI
    Contrastive --> CLI
```

## Code map

| Path | Responsibility |
|---|---|
| `lm/corpus.py` | Small, intentionally repetitive built-in training text. |
| `lm/ngram_model.py` | `NGramLanguageModel`: trains n-gram counts from the corpus and exposes `next_token_probs(context)`, the single interface every decoding strategy depends on. |
| `decoding/greedy.py` | Always picks `argmax` of the next-token distribution. |
| `decoding/sampling.py` | Multinomial sampling with a `temperature` parameter that reshapes the distribution before sampling. |
| `decoding/beam_search.py` | Keeps the top `beam_width` cumulative-log-probability sequences alive at each step instead of one. |
| `decoding/embeddings.py` | Deterministic hash-based pseudo-embeddings and cosine similarity, standing in for a real model's hidden states. |
| `decoding/contrastive_search.py` | Balances next-token probability against a degeneration penalty (similarity to already-generated tokens) using `embeddings.py`. |
| `cli.py` | Trains the model once and runs all four strategies on the same prompt, printing generated text and a simple repetition-rate metric for each. |
| `tests/` | Determinism, reproducibility, and quality-of-decoding checks (e.g. beam search finds an equal-or-better sequence than greedy; contrastive search reduces repetition vs. greedy). |

## Run it

```bash
pip install -r requirements.txt

python cli.py
# python cli.py --max-new-tokens 40 --beam-width 5 --temperature 0.8 --alpha 0.6

pytest
```

No API key, GPU, or model download required -- the "model" is a few
hundred words of built-in text and a few hundred n-gram counts, trained
in milliseconds at startup.
