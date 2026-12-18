from collections import defaultdict
from itertools import product
from math import inf

import pytest

from spellcontext.edit_alignment import one_edit_paths, replay_edits, shortest_edit_script
from spellcontext.edit_distance import damerau_levenshtein_distance
from spellcontext.error_model import ErrorModel, ErrorModelConfig


def _toy_words(alphabet, maximum):
    return ["".join(symbols) for n in range(maximum + 1) for symbols in product(alphabet, repeat=n)]


@pytest.mark.parametrize(("source", "target", "operations"), [
    ("a", "aa", ("insertion",)), ("aa", "a", ("deletion",)), ("a", "b", ("substitution",)),
    ("ab", "ba", ("transposition",)), ("ca", "abc", ("transposition", "insertion")),
    ("aab", "baa", ("insertion", "deletion")), ("abab", "abab", ()),
])
def test_alignment_replays_unrestricted_minimum(source, target, operations):
    script = shortest_edit_script(source, target)
    assert script is not None
    assert replay_edits(source, script) == target
    assert len(script) == damerau_levenshtein_distance(source, target)
    assert tuple(edit.operation for edit in script) == operations


def test_repeated_positions_and_ambiguous_minimum_choose_deterministically():
    assert [e.position for e in one_edit_paths("aa", "a")] == [0, 1]
    assert [e.position for e in one_edit_paths("a", "aaa")] == []
    assert [e.position for e in one_edit_paths("aa", "aaa")] == [0, 1, 2]
    assert shortest_edit_script("aa", "a")[0].position == 0
    assert [e.position for e in shortest_edit_script("ab", "cc")] == [0, 1]
    assert shortest_edit_script("aaa", "bbb") is None


def test_one_edit_uniform_hand_calculation_and_direction():
    uniform = ErrorModel.fit([], ErrorModelConfig(alphabet="ab", max_distance=1))
    assert uniform.likelihood("aa", "a") == pytest.approx(1 / 6)
    assert uniform.likelihood("", "a") == pytest.approx(1 / 3)
    assert uniform.likelihood("ba", "ab") == pytest.approx(1 / 4)
    trained = ErrorModel.fit([("a", "b")] * 5, ErrorModelConfig(alphabet="abc", max_distance=1))
    assert trained.substitution_counts["a"]["b"] == 5
    assert trained.substitution_counts["b"]["a"] == 0
    assert trained.likelihood("b", "a") > trained.likelihood("a", "b") > 0
    assert trained.likelihood("c", "a") > 0


def _enumerate_uniform_step(word):
    """Independent reference: enumerate explicit outputs and preserve multiplicities."""
    moves = {
        "insert": [word[:i] + letter + word[i:] for i in range(len(word) + 1) for letter in "ab"],
        "delete": [word[:i] + word[i + 1:] for i in range(len(word))],
        "substitute": [word[:i] + ("b" if value == "a" else "a") + word[i + 1:]
                       for i, value in enumerate(word)],
        "swap": [word[:i] + word[i:i + 2][::-1] + word[i + 2:]
                 for i in range(len(word) - 1) if word[i] != word[i + 1]],
    }
    active = [results for results in moves.values() if results]
    outcomes = defaultdict(float)
    for results in active:
        for result in results:
            outcomes[result] += 1 / (len(results) * len(active))
    return outcomes


@pytest.mark.parametrize("intended", ["a", "aa", "ab", "aba"])
def test_word_likelihood_matches_independent_exhaustive_paths(intended):
    model = ErrorModel.fit([], ErrorModelConfig(alphabet="ab", identity_probability=0.2))
    expected = defaultdict(float, {intended: 0.2})
    for intermediate, first_mass in _enumerate_uniform_step(intended).items():
        expected[intermediate] += 0.4 * first_mass
        second = _enumerate_uniform_step(intermediate)
        allowed = sum(p for output, p in second.items() if output != intended)
        for output, p in second.items():
            if output != intended:
                expected[output] += 0.4 * first_mass * p / allowed
    actual = {word: model.likelihood(word, intended) for word in _toy_words("ab", len(intended) + 2)}
    assert actual == pytest.approx({word: expected[word] for word in actual})
    assert sum(actual.values()) == pytest.approx(1)


def test_two_edit_fitting_exclusions_and_round_trip():
    model = ErrorModel.fit([("ca", "abc"), ("abc", "abc"), ("aaa", "bbb")], ErrorModelConfig(alphabet="abc"))
    assert model.training_stats.seen == 3
    assert model.training_stats.used == model.training_stats.identical == model.training_stats.beyond_radius == 1
    assert model.edit_budget_counts == {"1": 0, "2": 1}
    assert model.operation_counts["insertion"] == model.operation_counts["transposition"] == 1
    assert model.log_likelihood("ca", "ca") == -inf
    restored = ErrorModel.from_dict(model.to_dict())
    assert restored.log_likelihood("abc", "ca") == model.log_likelihood("abc", "ca")


def test_skewed_reversal_stays_normalized_without_subtraction_cancellation():
    model = ErrorModel.fit([("a", "")] * 5, ErrorModelConfig(alphabet="ab", alpha=1e-100))
    probabilities = [model.likelihood(x, "a") for x in _toy_words("ab", 3)]
    assert sum(probabilities) == pytest.approx(1)


@pytest.mark.parametrize("options", [{"alpha": 0}, {"alpha": float("inf")}, {"alphabet": "aa"},
                                      {"max_distance": 3}, {"identity_probability": 1}])
def test_invalid_error_configuration(options):
    with pytest.raises(ValueError):
        ErrorModelConfig(**options)
