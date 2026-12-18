import json
from math import exp

import pytest

from spellcontext.bigram_model import END, START, UNKNOWN, BigramLanguageModel
from spellcontext.candidate_generator import CandidateGenerator
from spellcontext.contextual_benchmark import HeldOutSentence, build_contextual_benchmark, evaluate_contextual
from spellcontext.contextual_corrector import ContextualCorrector
from spellcontext.error_model import ErrorModel
from spellcontext.noisy_channel import NoisyChannelCorrector
from spellcontext.phase5_validation import Pair
from spellcontext.unigram_model import UnigramLanguageModel


def test_exact_bigram_counts_boundaries_unknown_and_normalization():
    model = BigramLanguageModel.fit([["A", "b"], ["z"], ["a"]], {"a", "b", "new"}, alpha=0.5)
    assert model.sentence_count == 3
    assert model.unigram_counts == {"a": 2, "b": 1, UNKNOWN: 1}
    assert model.bigram_counts == {START: {"a": 2, UNKNOWN: 1}, "a": {"b": 1, END: 1},
                                   "b": {END: 1}, UNKNOWN: {END: 1}}
    assert START not in model.support and END in model.support and UNKNOWN in model.support
    assert model.probability("b", "a") == pytest.approx(1.5 / 4.5)
    assert model.probability("b", "b") == pytest.approx(0.5 / 3.5)
    assert model.probability("a", "new") == pytest.approx(1 / 5)
    assert model.probability("other", START) == model.probability(UNKNOWN, START)
    assert exp(model.log_probability(END, "missing")) == pytest.approx(1.5 / 3.5)
    for previous in (START, *sorted(model.vocabulary), "unknown"):
        assert sum(model.probability(word, previous) for word in model.support) == pytest.approx(1)
    with pytest.raises(ValueError):
        model.probability(START, "a")
    with pytest.raises(ValueError):
        model.probability("a", END)


def test_serialization_probability_and_immutable_tables():
    model = BigramLanguageModel.fit([["a", "b"], ["a"]], {"a", "b"}, alpha=0.1)
    data = json.loads(json.dumps(model.to_dict()))
    restored = BigramLanguageModel.from_dict(data)
    assert restored.to_dict() == model.to_dict()
    assert restored.log_probability("a", START) == model.log_probability("a", START)
    with pytest.raises(TypeError):
        model.bigram_counts[START]["a"] = 10
    data["bigram_counts"][START]["a"] += 1
    with pytest.raises(ValueError, match="balance"):
        BigramLanguageModel.from_dict(data)


@pytest.mark.parametrize("alpha", [0, -1, float("nan"), float("inf"), True])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        BigramLanguageModel.fit([["a"]], {"a"}, alpha=alpha)


def _models(weight=1.0):
    sentences = [("walked", "across", "the"), ("ten", "acres", "of")]
    unigram = UnigramLanguageModel.fit(token for sent in sentences for token in sent)
    bigram = BigramLanguageModel.fit(sentences, unigram.vocabulary)
    noise = ErrorModel.fit([("across", "acress"), ("acres", "acress")])
    baseline = NoisyChannelCorrector(CandidateGenerator(unigram.vocabulary), unigram, noise)
    return baseline, bigram, ContextualCorrector(baseline, bigram, context_weight=weight)


def test_contextual_ranking_one_edit_candidate_set_and_boundaries():
    _, bigram, model = _models()
    one = ("walked", "acress", "the")
    two = ("ten", "acress", "of")
    m1, m2 = model.compare_sentence(one, 1)
    assert m2[0].word == "across"
    assert model.top_1(two, 1).word == "acres"
    assert len(model.top_k(one, 1, 3)) == len(m1)
    assert {r.word for r in m1} == {r.word for r in m2}
    first = m2[0]
    assert first.log_score == pytest.approx(first.baseline.log_score +
                                            bigram.log_probability("across", "walked") +
                                            bigram.log_probability("the", "across"))
    _, singleton = model.compare_sentence(("acress",), 0)
    row = singleton[0]
    assert row.left_log_probability == bigram.log_probability(row.word, START)
    assert row.right_log_probability == bigram.log_probability(END, row.word)
    _, right = model.compare("acress", right="the")
    assert right[0].left_log_probability is None
    assert right[0].right_log_probability is not None
    assert model.top_1(("qqqqqqqqqqqq",), 0) is None


def test_zero_weight_and_missing_context_reproduce_every_baseline_row():
    baseline, _, zero = _models(0)
    m1, m2 = zero.compare_sentence(("walked", "acress", "the"), 1)
    assert m1 == baseline.rank("acress")
    assert [r.baseline for r in m2] == m1
    assert [(r.log_score, r.rank) for r in m2] == [(r.log_score, r.rank) for r in m1]
    _, _, nonzero = _models()
    m1, m2 = nonzero.compare("acress")
    assert [(r.word, r.log_score, r.rank) for r in m2] == [(r.word, r.log_score, r.rank) for r in m1]
    with pytest.raises(ValueError):
        zero.compare_sentence(("acress",), -1)


def test_ties_and_incompatible_candidate_vocabulary():
    baseline, bigram, _ = _models()
    tied_prior = UnigramLanguageModel.fit(["ab", "ba"])
    channel = ErrorModel.fit([])
    scorer = NoisyChannelCorrector(CandidateGenerator(tied_prior.vocabulary), tied_prior, channel)
    lm = BigramLanguageModel.fit([["ab"], ["ba"]], tied_prior.vocabulary)
    model = ContextualCorrector(scorer, lm, context_weight=1)
    m1, m2 = model.compare_sentence(("aa",), 0)
    assert m2[0].log_score == pytest.approx(m2[1].log_score)
    assert [row.word for row in m2] == ["ab", "ba"]
    assert model.rerank(m1[::-1], left=START, right=END) == m2
    with pytest.raises(ValueError, match="vocabularies"):
        ContextualCorrector(baseline, lm, context_weight=1)
    with pytest.raises(ValueError, match="nonnegative"):
        ContextualCorrector(baseline, bigram, context_weight=-1)


def test_benchmark_seed_exact_replacement_and_split_isolation():
    sentences = [HeldOutSentence("s1", ("acres", "of", "acres")), HeldOutSentence("s2", ("walked", "across", "the")),
                 HeldOutSentence("s3", ("acres", "of", "acres")), HeldOutSentence("s4", ()),
                 HeldOutSentence("s5", ("no", "quasar"))]
    pairs = [Pair("p1", "acress", "acres"), Pair("p2", "acress", "across"), Pair("p3", "acress", "acres"),
             Pair("p4", "berd", "bird"), Pair("p5", "qasar", "quasar"), Pair("p6", "acre", "acres")]
    options = {"sentence_split": "validation", "pair_split": "validation", "excluded_observed": {"qasar"}}
    result = build_contextual_benchmark(sentences, pairs, **options)
    assert result == build_contextual_benchmark(reversed(sentences), reversed(pairs), **options)
    assert result.audit["duplicate_sentences"] == result.audit["empty_sentences"] == 1
    assert result.audit["pair_exclusions"] == {"duplicate_pair": 1, "excluded_observed": 1,
                                              "sentence_already_selected": 1, "target_unavailable": 1}
    assert len({example.sentence_id for example in result.examples}) == len(result.examples) == 2
    for example in result.examples:
        assert example.original[example.position] == example.target
        assert example.corrupted[example.position] == example.observed
        assert sum(a != b for a, b in zip(example.original, example.corrupted, strict=True)) == 1
    for sentence_split, pair_split in (("validation", "test"), ("train", "train")):
        with pytest.raises(ValueError, match="same held-out split"):
            build_contextual_benchmark(sentences, pairs, sentence_split=sentence_split, pair_split=pair_split)


def test_same_corrupted_sentence_at_same_position_is_not_reused():
    sentences = [HeldOutSentence("s1", ("cat", "ran")), HeldOutSentence("s2", ("bat", "ran"))]
    pairs = [Pair("p1", "dat", "cat"), Pair("p2", "dat", "bat")]
    benchmark = build_contextual_benchmark(sentences, pairs, sentence_split="validation", pair_split="validation")
    assert len(benchmark.examples) == benchmark.audit["pair_exclusions"]["duplicate_context"] == 1


def test_shared_denominator_and_disagreement_include_uncovered_cases():
    _, _, corrector = _models()
    benchmark = build_contextual_benchmark(
        [HeldOutSentence("s1", ("walked", "across", "the")), HeldOutSentence("s2", ("ten", "acres", "of")),
         HeldOutSentence("s3", ("enormous",))],
        [Pair("p1", "acress", "across"), Pair("p2", "acress", "acres"), Pair("p3", "zzz", "enormous")],
        sentence_split="validation", pair_split="validation",
    )
    rows, metrics = evaluate_contextual(benchmark, corrector)
    assert len(rows) == metrics["pairs"] == 3
    assert metrics["candidate_coverage"]["count"] == 2
    assert metrics["models"]["M2"]["top1"]["count"] == 2
    assert metrics["models"]["M2"]["top1"]["denominator"] == 3
    assert metrics["agreement"]["top1"]["both_wrong"] == 1
    assert sum(metrics["agreement"]["top3"].values()) == 3
