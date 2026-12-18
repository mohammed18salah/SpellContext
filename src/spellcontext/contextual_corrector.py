"""Rescore M1's candidate list with a two-sided bigram feature."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite

from ._probability import finite_number
from .bigram_model import END, START, BigramLanguageModel
from .noisy_channel import NoisyChannelCorrector, RankedCandidate


@dataclass(frozen=True, slots=True)
class ContextualCandidate:
    baseline: RankedCandidate
    left_log_probability: float | None
    right_log_probability: float | None
    context_weight: float
    log_score: float
    rank: int

    @property
    def word(self) -> str:
        return self.baseline.word

    @property
    def edit_distance(self) -> int:
        return self.baseline.edit_distance

    @property
    def context_score(self) -> float:
        return (self.left_log_probability or 0.0) + (self.right_log_probability or 0.0)


class ContextualCorrector:
    def __init__(self, baseline: NoisyChannelCorrector, bigram: BigramLanguageModel, *, context_weight: float) -> None:
        if baseline.candidate_radius != 2 or baseline.error_radius != 2:
            raise ValueError("contextual scoring requires a frozen M1 and a radius-two candidate index and channel")
        if baseline.candidate_vocabulary != bigram.vocabulary:
            raise ValueError("the bigram and M1 candidate vocabularies must match")
        weight = finite_number(context_weight, "context weight")
        if weight < 0:
            raise ValueError("context weight must be nonnegative")
        self._baseline = baseline
        self._bigram = bigram
        self._weight = weight

    def compare(
        self, observed: str, *, left: str | None = None, right: str | None = None,
    ) -> tuple[list[RankedCandidate], list[ContextualCandidate]]:
        """Return both rankings from one M1 computation; None omits that side."""
        m1 = self._baseline.rank(observed, mode="M1")
        return m1, self.rerank(m1, left=left, right=right)

    def rerank(
        self, m1: Sequence[RankedCandidate], *, left: str | None = None, right: str | None = None,
    ) -> list[ContextualCandidate]:
        """Rescore this baseline's precomputed M1 rows, useful for validation grids."""
        if self._weight == 0 or (left is None and right is None):
            return [ContextualCandidate(row, None, None, self._weight, row.log_score, row.rank) for row in m1]
        scored = []
        for row in m1:
            lprob = self._bigram.log_probability(row.word, left) if left is not None else None
            rprob = self._bigram.log_probability(right, row.word) if right is not None else None
            context = (lprob or 0.0) + (rprob or 0.0)
            score = row.log_score + self._weight * context
            if isfinite(row.log_score) and not isfinite(score):
                raise ValueError("context weight produced an unrepresentable score")
            scored.append(ContextualCandidate(row, lprob, rprob, self._weight, score, row.rank))
        scored.sort(key=lambda row: (-row.log_score, row.edit_distance, row.word))
        return [replace(row, rank=index) for index, row in enumerate(scored, 1)]

    def compare_sentence(
        self, tokens: Sequence[str], position: int,
    ) -> tuple[list[RankedCandidate], list[ContextualCandidate]]:
        """Score one designated token, using boundaries at true sentence edges."""
        if isinstance(tokens, (str, bytes)):
            raise TypeError("tokens must be a sequence of word tokens")
        if type(position) is not int or not 0 <= position < len(tokens):
            raise ValueError("the corrupted token position is outside the sentence")
        left = tokens[position - 1] if position else START
        right = tokens[position + 1] if position + 1 < len(tokens) else END
        return self.compare(tokens[position], left=left, right=right)

    def top_k(
        self, tokens: Sequence[str], position: int, k: int = 3,
    ) -> list[ContextualCandidate]:
        if type(k) is not int or k < 0:
            raise ValueError("k must be a nonnegative integer")
        return [row for row in self.compare_sentence(tokens, position)[1] if isfinite(row.log_score)][:k]

    def top_1(self, tokens: Sequence[str], position: int) -> ContextualCandidate | None:
        return next(iter(self.top_k(tokens, position, 1)), None)
