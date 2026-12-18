from math import exp, inf, isfinite

import pytest

from spellcontext.unigram_model import UnigramLanguageModel


def test_mle_training_counts_and_support():
    model = UnigramLanguageModel.fit(iter([" CAT ", "cat", "Dog"]))
    assert model.counts == {"cat": 2, "dog": 1}
    assert model.total_tokens == 3
    assert model.vocabulary_size == 2
    assert model.vocabulary == model.support == {"cat", "dog"}
    assert model.probability("cat") == pytest.approx(2 / 3)
    assert sum(map(model.probability, model.support)) == pytest.approx(1)
    assert model.probability("new") == 0
    assert model.log_probability("new") == -inf


@pytest.mark.parametrize(("policy", "denominator"), [("zero", 5), ("bucket", 6)])
def test_additive_probabilities_are_normalized(policy, denominator):
    model = UnigramLanguageModel.fit(["cat", "cat", "dog"], alpha=1, unknown_policy=policy)
    assert exp(model.log_probability("cat")) == pytest.approx(3 / denominator)
    assert model.probability("new") == pytest.approx(1 / denominator if policy == "bucket" else 0)
    assert sum(map(model.probability, model.support)) == pytest.approx(1)
    assert model.vocabulary_size == 2
    assert UnigramLanguageModel.from_dict(model.to_dict()).to_dict() == model.to_dict()


@pytest.mark.parametrize("alpha", [-1, True, float("nan"), float("inf")])
def test_invalid_unigram_smoothing(alpha):
    with pytest.raises(ValueError):
        UnigramLanguageModel.fit(["word"], alpha=alpha)


def test_empty_reserved_and_incompatible_inputs():
    with pytest.raises(ValueError):
        UnigramLanguageModel.fit([])
    with pytest.raises(ValueError):
        UnigramLanguageModel.fit(["word"], unknown_policy="bucket")
    with pytest.raises(ValueError):
        UnigramLanguageModel.fit(["<unk>"], alpha=1, unknown_policy="bucket")
    with pytest.raises(ValueError):
        UnigramLanguageModel.fit(["word"], unknown_policy="invalid")
    with pytest.raises(TypeError):
        UnigramLanguageModel.fit("word")


def test_log_prior_does_not_require_representable_linear_probability():
    model = UnigramLanguageModel({"word": 10**200}, alpha=1e-300, unknown_policy="bucket")
    assert isfinite(model.log_probability("new"))
    assert model.probability("new") == 0
