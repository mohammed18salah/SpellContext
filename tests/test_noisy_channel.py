from math import log

import pytest

from spellcontext.candidate_generator import CandidateGenerator
from spellcontext.error_model import ErrorModel, ErrorModelConfig
from spellcontext.noisy_channel import NoisyChannelCorrector
from spellcontext.unigram_model import UnigramLanguageModel


def test_log_score_and_frequency_ranking_reversal():
    prior = UnigramLanguageModel.fit(["a", "a", "bb"])
    error = ErrorModel.fit([("bb", "b")] * 12, ErrorModelConfig(alphabet="ab", max_distance=1))
    engine = NoisyChannelCorrector(CandidateGenerator(prior.vocabulary), prior, error)
    assert engine.top_1("b", mode="M0").word == "a"
    assert engine.top_1("b").word == "bb"
    top = engine.top_1("b")
    assert top.unigram_probability == pytest.approx(1 / 3)
    assert top.error_likelihood == pytest.approx(13 / 15)
    assert top.log_score == pytest.approx(log(1 / 3) + log(13 / 15))
    assert engine.top_1("b", mode="M0").log_error_likelihood is None


def test_rank_is_independent_of_candidate_order_and_top_k_handles_ties():
    class Reversed(CandidateGenerator):
        def generate(self, word, *, include_original=False):
            return super().generate(word, include_original=include_original)[::-1]

    prior = UnigramLanguageModel.fit(["ax", "bx", "by", "cy"])
    engine = NoisyChannelCorrector(CandidateGenerator(prior.vocabulary), prior)
    reverse = NoisyChannelCorrector(Reversed(prior.vocabulary), prior)
    assert engine.rank("cx", mode="M0") == reverse.rank("cx", mode="M0")
    assert [x.word for x in reverse.top_k("cx", 3, mode="M0")] == ["ax", "bx", "cy"]
    assert [x.rank for x in reverse.top_k("cx", 3, mode="M0")] == [1, 2, 3]
    assert engine.top_1("nothing", mode="M0") is None
    assert engine.top_k("cx", 0, mode="M0") == []
    with pytest.raises(ValueError):
        engine.rank("cx", mode="M2")


def test_original_word_policy_distinguishes_retrieval_from_identity_mass():
    prior = UnigramLanguageModel.fit(["ab", "ba"])
    generator = CandidateGenerator(prior.vocabulary)
    channel = ErrorModel.fit([], ErrorModelConfig(alphabet="ab", identity_probability=0.9))
    assert NoisyChannelCorrector(generator, prior, channel).top_1("ab").word == "ba"
    assert NoisyChannelCorrector(generator, prior, channel, include_original=True).top_1("ab").word == "ab"
    only = UnigramLanguageModel.fit(["ab"])
    zero = ErrorModel.fit([], ErrorModelConfig(alphabet="ab"))
    corrector = NoisyChannelCorrector(CandidateGenerator(only.vocabulary), only, zero, include_original=True)
    assert corrector.rank("ab")[0].error_likelihood == 0
    assert corrector.top_1("ab") is None


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), 0.5])
def test_rejects_invalid_log_scores(monkeypatch, invalid):
    prior = UnigramLanguageModel.fit(["word"])
    engine = NoisyChannelCorrector(CandidateGenerator(prior.vocabulary), prior)
    monkeypatch.setattr(prior, "log_probability", lambda word: invalid)
    with pytest.raises(ValueError, match="invalid log probability"):
        engine.rank("wrod", mode="M0")
