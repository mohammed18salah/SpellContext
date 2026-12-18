import pytest

from spellcontext.noisy_channel import RankedCandidate
from spellcontext.phase5_validation import Checkpoint
from spellcontext.phase7_tuning import pack_rank, ranked_indices, select_best, top_words, unpack_rank


def test_selection_prioritizes_top1_then_top3_then_smaller_weight_and_alpha():
    rows = [{"top1_correct": 2, "top3_correct": 5, "lambda": 0, "alpha": .01},
            {"top1_correct": 3, "top3_correct": 3, "lambda": 0, "alpha": .01},
            {"top1_correct": 3, "top3_correct": 4, "lambda": 1, "alpha": .01},
            {"top1_correct": 3, "top3_correct": 4, "lambda": .25, "alpha": 1},
            {"top1_correct": 3, "top3_correct": 4, "lambda": .25, "alpha": .1}]
    assert select_best(rows) is rows[-1]
    assert select_best(reversed(rows)) is rows[-1]


def test_cached_scores_preserve_zero_weight_rank_and_handle_zero_probability():
    rows = [RankedCandidate("one", 1, .1, .1, -2, -2, -4, 1),
            RankedCandidate("two", 2, .1, .1, -2, -3, -5, 2),
            RankedCandidate("new", 1, .1, 0, -2, float("-inf"), float("-inf"), 3)]
    terms = [[-2, -2], [-.5, -.5], [-.1, -.1]]
    assert unpack_rank(pack_rank(rows)) == rows
    assert pack_rank(rows)[2]["log_score"] is None
    assert ranked_indices(rows, terms, 0) == [(0, -4), (1, -5), (2, float("-inf"))]
    assert top_words(rows, ranked_indices(rows, terms, .5)) == ["two", "one"]


def test_cached_score_ties_use_distance_then_word():
    rows = [RankedCandidate("two", 2, .1, .1, -2, -2, -4, 1),
            RankedCandidate("one", 1, .1, .1, -2, -3, -5, 2),
            RankedCandidate("few", 1, .1, .1, -2, -4, -6, 3)]
    assert top_words(rows, ranked_indices(rows, [[-1, -2], [-1, -1], [-.5, -.5]], 1)) == ["few", "one", "two"]


def test_context_checkpoint_refuses_a_changed_benchmark_or_bigram_fingerprint(tmp_path):
    path = tmp_path / "context.sqlite3"
    checkpoint = Checkpoint(path, "original-fingerprint")
    checkpoint.store("ctx:fixture", {"terms": [[[-.5, -.2]]]})
    assert Checkpoint(path, "original-fingerprint").results == checkpoint.results
    with pytest.raises(ValueError, match="does not match"):
        Checkpoint(path, "different-fingerprint")
