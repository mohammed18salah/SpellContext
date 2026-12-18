"""Context-free M0 and M1 spelling ranking over shared candidates."""

from dataclasses import dataclass
from collections.abc import Iterable
from math import exp, isfinite, isnan

from .candidate_generator import Candidate, CandidateGenerator
from .error_model import ErrorModel
from .unigram_model import UnigramLanguageModel


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    word: str
    edit_distance: int
    unigram_probability: float
    error_likelihood: float | None
    log_prior: float
    log_error_likelihood: float | None
    log_score: float
    rank: int


class NoisyChannelCorrector:
    """M0 uses only the prior. M1 adds a normalized edit-channel log likelihood."""

    def __init__(
        self, generator: CandidateGenerator, unigram: UnigramLanguageModel, error_model: ErrorModel | None = None,
        *, include_original: bool = False,
    ) -> None:
        if not isinstance(include_original, bool):
            raise TypeError("include_original must be a boolean")
        if not generator.vocabulary <= unigram.vocabulary:
            raise ValueError("candidate vocabulary must come from the unigram training vocabulary")
        self._generator = generator
        self._unigram = unigram
        self._error_model = error_model
        self._include_original = include_original

    @property
    def candidate_vocabulary(self) -> frozenset[str]:
        return self._generator.vocabulary

    @property
    def candidate_radius(self) -> int:
        return self._generator.max_distance

    @property
    def error_radius(self) -> int | None:
        return self._error_model.config.max_distance if self._error_model is not None else None

    def rank(self, observed: str, *, mode: str = "M1") -> list[RankedCandidate]:
        candidates = self._generator.generate(observed, include_original=self._include_original)
        return self.rank_candidates(observed, candidates, mode=mode)

    def rank_candidates(
        self, observed: str, candidates: Iterable[Candidate], *, mode: str = "M1",
    ) -> list[RankedCandidate]:
        """Score candidates already retrieved under this corrector's policy."""
        if mode not in ("M0", "M1"):
            raise ValueError("mode must be M0 or M1")
        error_model = self._error_model if mode == "M1" else None
        if mode == "M1" and error_model is None:
            raise ValueError("M1 requires an error model")
        scored = []
        for candidate in candidates:
            prior = _valid_log(self._unigram.log_probability(candidate.word))
            error = _valid_log(error_model.log_likelihood(observed, candidate.word)) if error_model else None
            score = prior if error is None else prior + error
            scored.append((score, candidate, prior, error))
        scored.sort(key=lambda row: (-row[0], row[1].edit_distance, row[1].word))
        return [
            RankedCandidate(candidate.word, candidate.edit_distance, exp(prior), exp(error) if error is not None else None,
                            prior, error, score, rank)
            for rank, (score, candidate, prior, error) in enumerate(scored, 1)
        ]

    def top_k(self, observed: str, k: int, *, mode: str = "M1") -> list[RankedCandidate]:
        """Return at most k feasible predictions. Zero-mass records remain in rank()."""
        if type(k) is not int or k < 0:
            raise ValueError("k must be a nonnegative integer")
        return [result for result in self.rank(observed, mode=mode) if isfinite(result.log_score)][:k]

    def top_1(self, observed: str, *, mode: str = "M1") -> RankedCandidate | None:
        return next(iter(self.top_k(observed, 1, mode=mode)), None)


def _valid_log(value: float) -> float:
    if isnan(value) or value > 1e-12:
        raise ValueError("invalid log probability from scoring model")
    return min(value, 0.0)
