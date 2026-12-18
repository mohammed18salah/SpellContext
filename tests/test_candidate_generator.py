import pytest

from candidate_generator import Candidate, CandidateGenerator
from spellcontext.candidate_evaluation import evaluate_candidates
from test_edit_distance import brute_force_distances, words_over


def test_normalization_deduplication_and_unchanged_vocabulary():
    vocabulary = [" Hello", "hello", "HELP", "help", "held"]
    generator = CandidateGenerator(vocabulary)
    assert generator.generate("  HELo  ") == [
        Candidate("held", 1), Candidate("hello", 1), Candidate("help", 1),
    ]
    assert vocabulary == [" Hello", "hello", "HELP", "help", "held"]
    vocabulary.append("helo")
    assert "helo" not in generator.vocabulary


def test_original_word_is_optional_without_suppressing_other_candidates():
    generator = CandidateGenerator({"the", "tee", "tea", "teaS"})
    assert generator.generate("The") == [Candidate("tee", 1), Candidate("tea", 2)]
    assert generator.generate("The", include_original=True) == [
        Candidate("the", 0), Candidate("tee", 1), Candidate("tea", 2),
    ]
    assert generator.generate("teh", include_original=True) == [
        Candidate("tea", 1), Candidate("tee", 1), Candidate("the", 1), Candidate("teas", 2),
    ]


def test_distance_two_survives_distance_one_and_missing_intermediates():
    vocabulary = ["ac", "abc", "zzz"]
    assert CandidateGenerator(vocabulary).generate("ca") == [Candidate("ac", 1), Candidate("abc", 2)]
    assert CandidateGenerator({"abc"}).generate("ca") == [Candidate("abc", 2)]
    assert CandidateGenerator(vocabulary, max_distance=1).generate("ca") == [Candidate("ac", 1)]
    assert CandidateGenerator(vocabulary, max_distance=0).generate("abc", include_original=True) == [
        Candidate("abc", 0),
    ]


def test_empty_queries_unknown_words_and_false_positive_signatures():
    generator = CandidateGenerator({"a", "ab", "abcd"})
    assert generator.generate("") == [Candidate("a", 1), Candidate("ab", 2)]
    assert generator.generate("zzzzzzzzz") == []
    assert CandidateGenerator({"abcd"}).generate("cdab") == []
    assert CandidateGenerator([]).generate("hello", include_original=True) == []


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_exhaustive_candidates_against_independent_brute_force(limit):
    words = words_over("abc", 4)
    vocabulary = words[1:]
    generator = CandidateGenerator(vocabulary, max_distance=limit)
    reversed_generator = CandidateGenerator(reversed(vocabulary), max_distance=limit)
    for query in words:
        graph = brute_force_distances(query, "abc", limit)
        expected = [Candidate(word, graph[word]) for word in vocabulary if word in graph]
        expected.sort(key=lambda candidate: (candidate.edit_distance, candidate.word))
        assert generator.generate(query, include_original=True) == expected
        without_original = [candidate for candidate in expected if candidate.word != query]
        assert generator.generate(query) == reversed_generator.generate(query) == without_original


@pytest.mark.parametrize("value", [None, 3, "word", b"word", ["word", 3]])
def test_invalid_vocabulary_types(value):
    with pytest.raises(TypeError):
        CandidateGenerator(value)


@pytest.mark.parametrize("value", ["", "   ", "two words", "café", "word2", "can't"])
def test_invalid_vocabulary_tokens(value):
    with pytest.raises(ValueError):
        CandidateGenerator([value])


def test_invalid_query_and_distance_options():
    generator = CandidateGenerator({"word"})
    with pytest.raises(TypeError):
        generator.generate(4)
    with pytest.raises(ValueError):
        generator.generate("two words")
    with pytest.raises(TypeError):
        generator.generate("word", include_original="yes")
    with pytest.raises(TypeError):
        CandidateGenerator({"word"}, max_distance=True)
    with pytest.raises(ValueError):
        CandidateGenerator({"word"}, max_distance=3)


def test_coverage_reports_independent_and_overlapping_conditions():
    generator = CandidateGenerator({"abc", "the", "longword", "hello"})
    result = evaluate_candidates(generator, [
        ("ca", "abc"), ("soz", "sun"), ("x", "longword"),
        ("x", "xyzzy"), ("HELO", "Hello"), ("the", "the"),
    ])
    assert result.examples == 6
    assert result.covered_targets == result.uncovered_targets == 3
    assert result.coverage_percent == 50.0
    assert result.targets_beyond_distance_two == result.out_of_vocabulary_targets == 2
    assert result.beyond_distance_two_percent == result.out_of_vocabulary_percent == 100 * 2 / 6
    assert result.beyond_distance_two_and_out_of_vocabulary == 1
    assert result.eligible_targets_missed == 0
    assert result.empty_candidate_sets == 3
    assert result.average_candidate_count == 0.5


def test_coverage_flags_eligible_miss_and_defines_empty_denominator():
    generator = CandidateGenerator({"abc"}, max_distance=1)
    assert evaluate_candidates(generator, [("ca", "abc")]).eligible_targets_missed == 1
    result = evaluate_candidates(generator, [])
    assert result.examples == result.empty_candidate_sets == result.total_candidates == 0
    assert result.coverage_percent is None
    assert result.average_candidate_count is None
