"""Corpus parsing, normalization, and deterministic partitioning."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import accumulate, chain, combinations
import random
import re
import unicodedata

SEED = 42
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_PERCENTAGES = dict(zip(SPLIT_NAMES, (70, 15, 15)))
ASCII_WORD = re.compile(r"[a-z]+")
TOKEN_RUN = re.compile(r"[^\W_]+")
SENTENCE_END = re.compile(r"""[.!?]+["'”’\)\]]*(?=\s|$)|\n[ \t\r]*\n""")


def normalize_word(value: str) -> str:
    """Preserve spelling and separators while normalizing casing and edge space."""
    return unicodedata.normalize("NFC", value.strip().lower())


def normalize_sentence(value: str) -> str:
    """Keep ASCII alphabetic token runs, without taking substrings of mixed runs."""
    normalized = normalize_word(value)
    return " ".join(token for token in TOKEN_RUN.findall(normalized) if ASCII_WORD.fullmatch(token))


@dataclass(frozen=True)
class Pair:
    correct_line: int
    misspelling_line: int
    correct_original: str
    misspelling_original: str

    @property
    def pair_id(self) -> str:
        return f"birkbeck-{self.misspelling_line:06d}"


@dataclass
class Birkbeck:
    pairs: list[Pair]
    issues: list[dict]
    line_count: int
    blank_lines: int
    headers: int
    normalized_targets: int


def parse_birkbeck(text: str) -> Birkbeck:
    lines = text.splitlines()
    pairs, issues = [], []
    headers = blank_lines = 0
    targets = set()
    target_line = 0
    target: str | None = None
    target_has_pairs = False
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            blank_lines += 1
        elif line.startswith("$"):
            if target is not None and not target_has_pairs:
                issues.append({"line": target_line, "value": f"${target}", "issue": "header_without_pairs"})
            target_line = line_number
            target = line[1:]
            target_has_pairs = False
            if target.strip():
                headers += 1
                targets.add(normalize_word(target))
            else:
                issues.append({"line": line_number, "value": line, "issue": "empty_header"})
                target = None
        elif target is None:
            issues.append({"line": line_number, "value": line, "issue": "misspelling_without_header"})
        else:
            pairs.append(Pair(target_line, line_number, target, line))
            target_has_pairs = True
    if target is not None and not target_has_pairs:
        issues.append({"line": target_line, "value": f"${target}", "issue": "header_without_pairs"})
    return Birkbeck(pairs, issues, len(lines), blank_lines, headers, len(targets))


def _word_flags(word: str) -> set[str]:
    flags = set()
    for character in word:
        if character.isspace() or character == "_":
            flags.add("multiword")
        if character != "_" and unicodedata.category(character).startswith("P"):
            flags.add("punctuation")
        elif character != "_" and not character.isspace() and not ("a" <= character <= "z"):
            flags.add("unsupported_character")
    if not word:
        flags.add("unsupported_character")
    return flags


EXCLUSION_REASONS = (
    "multiword", "punctuation", "unsupported_character", "identical_after_normalization", "normalized_duplicate",
)
PAIR_AUDIT_FLAGS = (*EXCLUSION_REASONS, "exact_duplicate")
EXPORT_PAIR_FIELDS = ("pair_id", "correct_normalized", "misspelling_normalized")
AUDIT_PAIR_FIELDS = (*EXPORT_PAIR_FIELDS, "correct_original", "misspelling_original", "correct_line",
                     "misspelling_line", *PAIR_AUDIT_FLAGS, "ambiguous_misspelling", "eligible",
                     "exclusion_reason", "split")


def audit_birkbeck(corpus: Birkbeck) -> tuple[list[dict], dict]:
    seen_original, seen_normalized = set(), set()
    targets_by_observation = defaultdict(set)
    eligible_targets_by_observation = defaultdict(set)
    rows = []
    for pair in corpus.pairs:
        original = (pair.correct_original, pair.misspelling_original)
        correct, observed = normalized = tuple(map(normalize_word, original))
        flags = _word_flags(correct) | _word_flags(observed)
        if correct == observed:
            flags.add("identical_after_normalization")
        if original in seen_original:
            flags.add("exact_duplicate")
        if normalized in seen_normalized:
            flags.add("normalized_duplicate")
        reason = next((name for name in EXCLUSION_REASONS if name in flags), "")
        seen_original.add(original)
        seen_normalized.add(normalized)
        targets_by_observation[observed].add(correct)
        if not reason:
            eligible_targets_by_observation[observed].add(correct)
        rows.append({
            "pair_id": pair.pair_id,
            "correct_original": original[0], "misspelling_original": original[1],
            "correct_normalized": correct, "misspelling_normalized": observed,
            "correct_line": pair.correct_line, "misspelling_line": pair.misspelling_line,
            **{flag: flag in flags for flag in PAIR_AUDIT_FLAGS},
            "eligible": not reason, "exclusion_reason": reason, "split": "",
        })
    ambiguous = {word for word, targets in targets_by_observation.items() if len(targets) > 1}
    eligible_ambiguous = {word for word, targets in eligible_targets_by_observation.items() if len(targets) > 1}
    for row in rows:
        row["ambiguous_misspelling"] = row["misspelling_normalized"] in ambiguous
    eligible = sum(row["eligible"] for row in rows)
    exclusions = Counter(row["exclusion_reason"] for row in rows)
    return rows, {
        "source_lines": corpus.line_count, "blank_lines": corpus.blank_lines,
        "nonempty_headers": corpus.headers, "unique_normalized_header_targets": corpus.normalized_targets,
        "parsed_pairs": len(rows), "eligible_pairs": eligible, "excluded_pairs": len(rows) - eligible,
        "parse_issues": dict(Counter(issue["issue"] for issue in corpus.issues)),
        "exclusions_by_primary_reason": {name: exclusions[name] for name in EXCLUSION_REASONS},
        "audit_flags": {name: sum(row[name] for row in rows) for name in PAIR_AUDIT_FLAGS},
        "ambiguous_observed_forms_all": len(ambiguous),
        "ambiguous_observed_forms_eligible": len(eligible_ambiguous),
        "eligible_pairs_with_ambiguous_form": sum(
            row["eligible"] and row["misspelling_normalized"] in eligible_ambiguous for row in rows
        ),
    }


def assign_groups(weights: Mapping[str, int], seed: int = SEED) -> dict[str, str]:
    """Shuffled groups with cut points nearest 70% and 85% of cumulative weight."""
    if len(weights) < len(SPLIT_NAMES) or min(weights.values()) < 1:
        raise ValueError("need at least three groups with positive weights")
    keys = sorted(weights)
    random.Random(seed).shuffle(keys)
    totals = [0, *accumulate(weights[key] for key in keys)]
    cut_points = [0]
    for percent, groups_left in ((70, 2), (85, 1)):
        low, high = cut_points[-1] + 1, len(keys) - groups_left
        target = totals[-1] * percent / 100
        upper = min(bisect_left(totals, target, low, high + 1), high)
        cut_points.append(min((max(upper - 1, low), upper), key=lambda cut: abs(totals[cut] - target)))
    cut_points.append(len(keys))
    return {
        key: split
        for split, start, stop in zip(SPLIT_NAMES, cut_points, cut_points[1:])
        for key in keys[start:stop]
    }


def pairwise_overlaps(groups: Mapping[str, set]) -> dict[str, int]:
    return {f"{left}__{right}": len(groups[left] & groups[right])
            for left, right in combinations(SPLIT_NAMES, 2)}


def split_birkbeck(rows: list[dict], seed: int = SEED) -> tuple[dict, dict]:
    eligible = [row for row in rows if row["eligible"]]
    assignments = assign_groups(Counter(row["correct_normalized"] for row in eligible), seed)
    subsets = {name: [] for name in SPLIT_NAMES}
    for row in eligible:
        row["split"] = assignments[row["correct_normalized"]]
        subsets[row["split"]].append(row)
    targets = {name: {row["correct_normalized"] for row in subset} for name, subset in subsets.items()}
    observations = {name: {row["misspelling_normalized"] for row in subset} for name, subset in subsets.items()}
    pairs = {name: {(row["correct_normalized"], row["misspelling_normalized"]) for row in subset}
             for name, subset in subsets.items()}
    overlap_targets, overlap_pairs = pairwise_overlaps(targets), pairwise_overlaps(pairs)
    if any(overlap_targets.values()) or any(overlap_pairs.values()):
        raise ValueError("Birkbeck target groups or normalized pairs cross split boundaries")
    development_forms = observations["train"] | observations["validation"]
    return subsets, {
        "counts": {name: {"pairs": len(subsets[name]), "target_groups": len(targets[name]),
                          "distinct_misspellings": len(observations[name])} for name in SPLIT_NAMES},
        "overlap_target_groups": overlap_targets,
        "overlap_normalized_pairs": overlap_pairs,
        "overlap_misspelling_forms": pairwise_overlaps(observations),
        "test_pairs_observed_in_train_or_validation": sum(
            row["misspelling_normalized"] in development_forms
            for row in subsets["test"]
        ),
    }


@dataclass(frozen=True)
class Sentence:
    sentence_id: str
    start_char: int
    end_char: int
    normalized: str

    @property
    def tokens(self) -> int:
        return self.normalized.count(" ") + 1


def split_text(text: str, seed: int = SEED) -> tuple[dict[str, list[Sentence]], dict]:
    sentences = {}
    duplicates = empty = segments = 0
    start = 0
    ends = (match.end() for match in SENTENCE_END.finditer(text))
    for end in chain(ends, (len(text),)):
        segment = text[start:end]
        start_char = start + len(segment) - len(segment.lstrip())
        end_char = end - (len(segment) - len(segment.rstrip()))
        start = end
        if not segment.strip():
            continue
        segments += 1
        normalized = normalize_sentence(segment)
        if not normalized:
            empty += 1
        elif normalized in sentences:
            duplicates += 1
        else:
            sentences[normalized] = Sentence(f"big-{segments:06d}", start_char, end_char, normalized)
    assignments = assign_groups(dict.fromkeys(sentences, 1), seed)
    subsets = {name: [] for name in SPLIT_NAMES}
    for sentence in sentences.values():
        subsets[assignments[sentence.normalized]].append(sentence)
    overlaps = pairwise_overlaps({name: {item.normalized for item in subset} for name, subset in subsets.items()})
    if any(overlaps.values()):
        raise ValueError("normalized sentences cross split boundaries")
    return subsets, {
        "source_lines": len(text.splitlines()), "segments": segments, "empty_normalized_segments": empty,
        "duplicate_normalized_sentences": duplicates, "unique_sentences": len(sentences),
        "split_counts": {name: {"sentences": len(subset), "tokens": sum(item.tokens for item in subset)}
                         for name, subset in subsets.items()},
        "overlap_normalized_sentences": overlaps,
    }
