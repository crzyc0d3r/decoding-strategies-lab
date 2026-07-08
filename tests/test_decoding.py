from decoding import beam_search, contrastive_search, greedy, sampling
from lm.ngram_model import NGramLanguageModel


def _model():
    return NGramLanguageModel.train()


def test_greedy_is_deterministic():
    model = _model()
    a = greedy.generate(model, max_new_tokens=15)
    b = greedy.generate(model, max_new_tokens=15)
    assert a == b
    assert len(a) > 0


def test_sampling_is_seed_reproducible():
    model = _model()
    a = sampling.generate(model, max_new_tokens=15, temperature=1.0, seed=42)
    b = sampling.generate(model, max_new_tokens=15, temperature=1.0, seed=42)
    assert a == b


def test_sampling_low_temperature_tends_towards_greedy_first_token():
    model = _model()
    greedy_tokens = greedy.generate(model, max_new_tokens=1)
    sampled = sampling.generate(model, max_new_tokens=1, temperature=0.05, seed=1)
    assert sampled == greedy_tokens


def test_beam_search_returns_requested_length_or_shorter():
    model = _model()
    tokens = beam_search.generate(model, max_new_tokens=15, beam_width=3)
    assert 0 < len(tokens) <= 15


def test_beam_search_finds_at_least_as_good_as_greedy():
    import math

    model = _model()
    greedy_tokens = greedy.generate(model, max_new_tokens=10)
    beam_tokens = beam_search.generate(model, max_new_tokens=10, beam_width=5)

    def sequence_log_prob(tokens):
        context = model.start_context()
        total = 0.0
        for tok in tokens:
            probs = model.next_token_probs(context)
            total += math.log(max(probs[tok], 1e-12))
            context = context + (tok,)
        return total

    assert sequence_log_prob(beam_tokens) >= sequence_log_prob(greedy_tokens) - 1e-9


def test_contrastive_search_avoids_immediate_repetition():
    model = _model()
    tokens = contrastive_search.generate(model, max_new_tokens=20, top_k=4, alpha=0.8)
    assert len(tokens) > 0
    # No immediate back-to-back repeats of the same token (a weak but
    # concrete symptom of the degeneration the penalty term targets).
    for a, b in zip(tokens, tokens[1:]):
        assert not (a == b), f"immediate repeat: {a!r} {b!r}"


def test_contrastive_search_reduces_trigram_repetition_vs_greedy():
    from cli import repetition_rate

    model = _model()
    greedy_tokens = greedy.generate(model, max_new_tokens=40)
    contrastive_tokens = contrastive_search.generate(model, max_new_tokens=40, top_k=4, alpha=0.8)
    assert repetition_rate(contrastive_tokens) <= repetition_rate(greedy_tokens)
