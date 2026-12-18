"""Candidate coverage diagnostics for caller-supplied labeled examples."""

from collections.abc import Iterable
from dataclasses import dataclass

from .candidate_generator import CandidateGenerator, normalize_candidate_token
from .edit_distance import bounded_damerau_levenshtein_distance


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    examples: int
    covered_targets: int
    targets_beyond_distance_two: int
    out_of_vocabulary_targets: int
    beyond_distance_two_and_out_of_vocabulary: int
    eligible_targets_missed: int
    empty_candidate_sets: int
    total_candidates: int

    @property
    def uncovered_targets(self) -> int:
        return self.examples - self.covered_targets

    @property
    def coverage_percent(self) -> float | None:
        return 100 * self.covered_targets / self.examples if self.examples else None

    @property
    def beyond_distance_two_percent(self) -> float | None:
        return 100 * self.targets_beyond_distance_two / self.examples if self.examples else None

    @property
    def out_of_vocabulary_percent(self) -> float | None:
        return 100 * self.out_of_vocabulary_targets / self.examples if self.examples else None

    @property
    def average_candidate_count(self) -> float | None:
        return self.total_candidates / self.examples if self.examples else None


def evaluate_candidates(
    generator: CandidateGenerator, examples: Iterable[tuple[str, str]],
) -> CandidateEvaluation:
    """Evaluate (observed, gold) pairs without opening files or fitting anything.

    The denominator includes empty candidate sets and out-of-vocabulary gold
    words. A gold word is eligible if it is in vocabulary and within two edits.
    This definition is fixed even if the supplied generator uses a smaller
    radius. Empty input has zero counts and undefined rates.
    """
    count = covered = beyond = oov = overlap = missed = empty = total = 0
    for observed, gold in examples:
        query = normalize_candidate_token(observed, allow_empty=True)
        target = normalize_candidate_token(gold)
        candidates = generator.generate(query, include_original=True)
        found = any(candidate.word == target for candidate in candidates)
        too_far = bounded_damerau_levenshtein_distance(query, target, 2) is None
        absent = target not in generator.vocabulary

        count += 1
        covered += found
        beyond += too_far
        oov += absent
        overlap += too_far and absent
        missed += not (too_far or absent or found)
        empty += not candidates
        total += len(candidates)
    return CandidateEvaluation(
        examples=count,
        covered_targets=covered,
        targets_beyond_distance_two=beyond,
        out_of_vocabulary_targets=oov,
        beyond_distance_two_and_out_of_vocabulary=overlap,
        eligible_targets_missed=missed,
        empty_candidate_sets=empty,
        total_candidates=total,
    )
