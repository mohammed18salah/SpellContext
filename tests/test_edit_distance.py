"""Compare the dynamic program with an independent graph of all legal edits."""

from itertools import product

import pytest

from edit_distance import bounded_damerau_levenshtein_distance, damerau_levenshtein_distance, distance_matrix


def words_over(alphabet: str, maximum_length: int) -> list[str]:
    return ["".join(letters) for length in range(maximum_length + 1) for letters in product(alphabet, repeat=length)]


def brute_force_distances(source: str, alphabet: str, radius: int) -> dict[str, int]:
    """Evaluate complete edit layers without using distances or a vocabulary."""
    distances = {source: 0}
    frontier = {source}
    for distance in range(1, radius + 1):
        next_frontier = set()
        for word in frontier:
            for index in range(len(word) + 1):
                before, after = word[:index], word[index:]
                next_frontier.update(before + letter + after for letter in alphabet)
                if after:
                    next_frontier.add(before + after[1:])
                    next_frontier.update(before + letter + after[1:] for letter in alphabet)
                if len(after) >= 2:
                    next_frontier.add(before + after[1] + after[0] + after[2:])
        frontier = next_frontier - distances.keys()
        distances.update(dict.fromkeys(frontier, distance))
    return distances


@pytest.mark.parametrize(("source", "target", "expected"), [
    ("same", "same", 0), ("cat", "coat", 1), ("coat", "cat", 1), ("cat", "cot", 1),
    ("teh", "the", 1), ("recieve", "receive", 1), ("ca", "abc", 2), ("book", "boook", 1),
    ("aab", "aba", 1), ("abcd", "badc", 2), ("", "", 0), ("", "cat", 3), ("cat", "", 3),
    ("ab", "abcdx", 3), ("Cat", "cat", 1), ("سلام", "سالم", 1), ("aaa", "bbb", 3),
])
def test_exact_bounded_and_symmetric(source, target, expected):
    assert damerau_levenshtein_distance(source, target) == expected
    assert damerau_levenshtein_distance(target, source) == expected
    for limit in range(5):
        bounded = expected if expected <= limit else None
        assert bounded_damerau_levenshtein_distance(source, target, limit) == bounded
        assert bounded_damerau_levenshtein_distance(target, source, limit) == bounded


def test_unrestricted_differs_from_optimal_string_alignment():
    # OSA allows the simple adjacent swap only from the immediately preceding
    # two-character prefixes. Compute it independently for the classic example.
    source, target = "CA", "ABC"
    osa = [[i + j for j in range(len(target) + 1)] for i in range(len(source) + 1)]
    for i in range(1, len(source) + 1):
        for j in range(1, len(target) + 1):
            osa[i][j] = min(osa[i - 1][j] + 1, osa[i][j - 1] + 1,
                            osa[i - 1][j - 1] + (source[i - 1] != target[j - 1]))
            if i >= 2 and j >= 2 and source[i - 2:i] == target[j - 2:j][::-1]:
                osa[i][j] = min(osa[i][j], osa[i - 2][j - 2] + 1)
    assert osa[-1][-1] == 3
    assert distance_matrix(source, target) == [[0, 1, 2, 3], [1, 1, 2, 2], [2, 1, 2, 2]]
    assert bounded_damerau_levenshtein_distance(source, target, 2) == 2


def test_exhaustive_exact_and_bounded_distances_against_graph():
    words = words_over("ab", 4)
    for source in words:
        reference = brute_force_distances(source, "ab", 4)
        for target in words:
            expected = reference[target]
            assert damerau_levenshtein_distance(source, target) == expected
            for limit in range(5):
                assert bounded_damerau_levenshtein_distance(source, target, limit) == (
                    expected if expected <= limit else None
                )


@pytest.mark.parametrize("bad", [None, b"word", 5, ["w", "o", "r", "d"]])
def test_invalid_string_types(bad):
    with pytest.raises(TypeError):
        damerau_levenshtein_distance(bad, "")
    with pytest.raises(TypeError):
        bounded_damerau_levenshtein_distance("", bad, 2)
    with pytest.raises(TypeError):
        distance_matrix("", bad)


@pytest.mark.parametrize("bad", [None, True, 1.5, "2"])
def test_invalid_bound_type(bad):
    with pytest.raises(TypeError):
        bounded_damerau_levenshtein_distance("a", "a", bad)


def test_negative_bound():
    with pytest.raises(ValueError):
        bounded_damerau_levenshtein_distance("a", "a", -1)
