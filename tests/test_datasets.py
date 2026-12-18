from collections import Counter

import pytest

from spellcontext.datasets import (
    assign_groups, audit_birkbeck, normalize_sentence, normalize_word, parse_birkbeck,
    split_birkbeck, split_text,
)


def test_parser_preserves_values_line_numbers_and_malformed_rows():
    parsed = parse_birkbeck("orphan\n$ Name  \n NaMe \n\n$\nother\n$lonely\n")
    assert parsed.blank_lines == 1
    assert parsed.headers == 2
    assert len(parsed.pairs) == 1
    pair = parsed.pairs[0]
    assert (pair.correct_original, pair.misspelling_original) == (" Name  ", " NaMe ")
    assert (pair.correct_line, pair.misspelling_line) == (2, 3)
    assert pair.pair_id == "birkbeck-000003"
    assert [issue["issue"] for issue in parsed.issues] == [
        "misspelling_without_header", "empty_header", "misspelling_without_header", "header_without_pairs",
    ]


def test_normalization_preserves_edit_signal_and_rejects_mixed_text_tokens():
    assert normalize_word("  CAFe\u0301\t") == "café"
    assert normalize_word("  Two_Words ") == "two_words"
    assert normalize_sentence(" THE  Café has Room2, 40 cups & well-known tea.") == "the has cups well known tea"


def test_audit_flags_exclusions_and_preserves_ambiguous_pairs():
    parsed = parse_birkbeck(
        "$House\nhuse\nhuse\nHUSE\nHOUSE\nhou se\nhou_se\nhou'se\nhous3\n"
        "$Horse\nhuse\n$Mouse\nmoues\n"
    )
    rows, stats = audit_birkbeck(parsed)
    assert stats["parsed_pairs"] == 10
    assert stats["eligible_pairs"] == 3
    assert stats["audit_flags"]["exact_duplicate"] == 1
    assert stats["exclusions_by_primary_reason"] == {
        "multiword": 2, "punctuation": 1, "unsupported_character": 1,
        "identical_after_normalization": 1, "normalized_duplicate": 2,
    }
    assert stats["ambiguous_observed_forms_eligible"] == 1
    assert {row["correct_normalized"] for row in rows
            if row["eligible"] and row["ambiguous_misspelling"]} == {"house", "horse"}


def test_group_assignment_is_repeatable_and_preserves_nonempty_splits():
    weights = {f"target-{i}": 1 for i in range(100)}
    assignments = assign_groups(weights)
    assert assignments == assign_groups(dict(reversed(list(weights.items()))))
    assert Counter(assignments.values()) == {"train": 70, "validation": 15, "test": 15}
    assert set(assign_groups({"heavy": 1000, "one": 1, "two": 1}).values()) == {
        "train", "validation", "test",
    }
    with pytest.raises(ValueError, match="three groups"):
        assign_groups({"only": 20})


def test_birkbeck_splits_by_intended_word_and_reports_form_overlap():
    rows, _ = audit_birkbeck(parse_birkbeck("$seat\nset\nseet\n$sent\nset\n$step\nsetp\n"))
    splits, audit = split_birkbeck(rows)
    assert sum(len(subset) for subset in splits.values()) == 4
    assert not any(audit["overlap_target_groups"].values())
    assert not any(audit["overlap_normalized_pairs"].values())
    assert sum(audit["overlap_misspelling_forms"].values()) == 1
    assert len({row["split"] for row in rows if row["correct_normalized"] == "seat"}) == 1
    assert splits == split_birkbeck(rows)[0]


def test_text_deduplicates_by_normalized_sentence_and_tracks_source_offsets():
    text = "First sentence.\nFIRST SENTENCE! Second sentence?\n\nThird sentence. 2026."
    subsets, stats = split_text(text)
    assert stats["duplicate_normalized_sentences"] == 1
    assert stats["empty_normalized_segments"] == 1
    assert not any(stats["overlap_normalized_sentences"].values())
    items = [item for subset in subsets.values() for item in subset]
    assert len(items) == 3
    for item in items:
        assert normalize_sentence(text[item.start_char:item.end_char]) == item.normalized
    assert next(item.start_char for item in items if item.normalized == "first sentence") == 0
