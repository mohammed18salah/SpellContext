"""Build and score paired, synthetic contextual benchmarks in memory."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from random import Random

from .candidate_generator import normalize_candidate_token
from .contextual_corrector import ContextualCorrector
from .datasets import SEED
from .phase5_validation import Pair

BENCHMARK_LABEL = "Synthetic contextual benchmark constructed from held-out sentences and observed Birkbeck spelling errors"


@dataclass(frozen=True, slots=True)
class HeldOutSentence:
    sentence_id: str
    tokens: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ContextualExample:
    split: str
    sentence_id: str
    pair_id: str
    original: tuple[str, ...]
    corrupted: tuple[str, ...]
    position: int
    target: str
    observed: str


@dataclass(frozen=True, slots=True)
class ContextualBenchmark:
    split: str
    examples: tuple[ContextualExample, ...]
    audit: dict
    label: str = BENCHMARK_LABEL


def build_contextual_benchmark(
    sentences: Iterable[HeldOutSentence], pairs: Iterable[Pair], *, sentence_split: str, pair_split: str,
    excluded_observed: Iterable[str] = (), seed: int = SEED,
) -> ContextualBenchmark:
    """Join independently supplied same-split inputs without consulting any model."""
    if sentence_split != pair_split or sentence_split not in ("validation", "test"):
        raise ValueError("sentences and pairs must come from the same held-out split")
    excluded = {normalize_candidate_token(word) for word in excluded_observed}
    ordered_pairs = sorted(pairs, key=lambda pair: pair.pair_id)
    if len({p.pair_id for p in ordered_pairs}) != len(ordered_pairs) or any(not p.pair_id for p in ordered_pairs):
        raise ValueError("expected unique, nonempty pair IDs")
    ordered_sentences = sorted(sentences, key=lambda sentence: sentence.sentence_id)
    if (len({s.sentence_id for s in ordered_sentences}) != len(ordered_sentences)
            or any(not s.sentence_id for s in ordered_sentences)):
        raise ValueError("expected unique, nonempty sentence IDs")

    exclusions: Counter[str] = Counter()
    eligible = []
    seen_pairs = set()
    for pair in ordered_pairs:
        observed, target = map(normalize_candidate_token, (pair.observed, pair.target))
        key = (observed, target)
        if key in seen_pairs:
            exclusions["duplicate_pair"] += 1
            continue
        seen_pairs.add(key)
        if observed == target:
            exclusions["unchanged_pair"] += 1
        elif observed in excluded:
            exclusions["excluded_observed"] += 1
        else:
            eligible.append(Pair(pair.pair_id, observed, target))

    targets = {pair.target for pair in eligible}
    occurrences: dict[str, list[tuple[str, tuple[str, ...], int]]] = defaultdict(list)
    unique_sentences = set()
    empty = duplicates = 0
    for sentence in ordered_sentences:
        if isinstance(sentence.tokens, (str, bytes)):
            raise TypeError("sentence tokens must be a token sequence")
        tokens = tuple(normalize_candidate_token(token) for token in sentence.tokens)
        if not tokens:
            empty += 1
        elif tokens in unique_sentences:
            duplicates += 1
        else:
            unique_sentences.add(tokens)
            for position, token in enumerate(tokens):
                if token in targets:
                    occurrences[token].append((sentence.sentence_id, tokens, position))

    rng = Random(seed)
    rng.shuffle(eligible)
    used_sentences = set()
    used_examples = set()
    examples = []
    for pair in eligible:
        if pair.target not in occurrences:
            exclusions["target_unavailable"] += 1
            continue
        choices = []
        had_unused_sentence = False
        for sentence_id, original, position in occurrences[pair.target]:
            if sentence_id in used_sentences:
                continue
            had_unused_sentence = True
            corrupted = (*original[:position], pair.observed, *original[position + 1:])
            if (corrupted, position) not in used_examples:
                choices.append((sentence_id, original, corrupted, position))
        if not choices:
            exclusions["duplicate_context" if had_unused_sentence else "sentence_already_selected"] += 1
            continue
        sentence_id, original, corrupted, position = rng.choice(choices)
        used_sentences.add(sentence_id)
        used_examples.add((corrupted, position))
        examples.append(ContextualExample(sentence_split, sentence_id, pair.pair_id, original, corrupted,
                                          position, pair.target, pair.observed))
    audit = {
        "seed": seed, "input_pairs": len(ordered_pairs), "input_sentences": len(ordered_sentences),
        "empty_sentences": empty, "duplicate_sentences": duplicates, "unique_sentences": len(unique_sentences),
        "eligible_pairs_before_matching": len(eligible), "eligible_unique_targets": len(targets),
        "targets_available": len(occurrences), "targets_unavailable": sorted(targets - occurrences.keys()),
        "source_occurrences_by_target": {word: len(occurrences[word]) if word in occurrences else 0
                                         for word in sorted(targets)},
        "available_pairs": sum(pair.target in occurrences for pair in eligible),
        "selected_pairs": len(examples), "selected_targets": len({example.target for example in examples}),
        "pair_exclusions": dict(sorted(exclusions.items())),
    }
    return ContextualBenchmark(sentence_split, tuple(sorted(examples, key=lambda example: example.pair_id)), audit)


def evaluate_contextual(benchmark: ContextualBenchmark, corrector: ContextualCorrector) -> tuple[list[dict], dict]:
    """Compare M1/M2 with identical retrieval and include all benchmark pairs."""
    rows = []
    for example in benchmark.examples:
        if example.split != benchmark.split:
            raise ValueError("benchmark contains a different split")
        m1, m2 = corrector.compare_sentence(example.corrupted, example.position)
        candidates = {row.word for row in m1}
        if candidates != {row.word for row in m2}:
            raise RuntimeError("contextual reranking changed the baseline candidate set")
        top = {name: [row.word for row in ranking if isfinite(row.log_score)][:3]
               for name, ranking in (("M1", m1), ("M2", m2))}
        rows.append({
            "pair_id": example.pair_id, "sentence_id": example.sentence_id,
            "covered": example.target in candidates, "candidate_count": len(candidates), "target": example.target,
            **{f"{name}_top3": words for name, words in top.items()},
        })
    total = len(rows)

    def measure(count: int) -> dict:
        return {"count": count, "denominator": total, "percent": 100 * count / total if total else None}

    models = {name: {f"top{k}": measure(sum(row["target"] in row[f"{name}_top3"][:k] for row in rows))
                     for k in (1, 3)} for name in ("M1", "M2")}
    agreement = {name: Counter() for name in ("top1", "top3")}
    for k in (1, 3):
        counts = agreement[f"top{k}"]
        for row in rows:
            first = row["target"] in row["M1_top3"][:k]
            second = row["target"] in row["M2_top3"][:k]
            counts[first, second] += 1
    labels = {(True, True): "both_correct", (False, True): "M2_only_correct",
              (True, False): "M1_only_correct", (False, False): "both_wrong"}
    return rows, {
        "label": benchmark.label, "split": benchmark.split, "pairs": total, "models": models,
        "candidate_coverage": measure(sum(row["covered"] for row in rows)),
        "M2_minus_M1_percentage_points": {
            key: 100 * (models["M2"][key]["count"] - models["M1"][key]["count"]) / total if total else None
            for key in ("top1", "top3")
        },
        "agreement": {key: {label: counts[case] for case, label in labels.items()} for key, counts in agreement.items()},
    }
