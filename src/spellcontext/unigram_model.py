"""A unigram distribution over a frozen training vocabulary."""

from collections import Counter
from collections.abc import Iterable, Mapping
from math import exp
from types import MappingProxyType

from ._probability import ZERO_LOG, finite_number, normalize_logs, smoothed_log_weights
from .candidate_generator import normalize_candidate_token
from .datasets import normalize_word


class UnigramLanguageModel:
    """Fit MLE (alpha=0) or additive probabilities on a finite support.

    The zero policy assigns strings outside training vocabulary zero mass.
    Under the bucket policy, all unknown queries resolve to one <unk> outcome
    with count zero. The bucket adds one to support size and needs alpha > 0.
    """

    UNKNOWN_TOKEN = "<unk>"

    def __init__(self, counts: Mapping[str, int], *, alpha: float = 0, unknown_policy: str = "zero") -> None:
        alpha = finite_number(alpha, "alpha")
        if alpha < 0 or unknown_policy not in ("zero", "bucket"):
            raise ValueError("use nonnegative alpha and unknown_policy zero or bucket")
        if unknown_policy == "bucket" and alpha == 0:
            raise ValueError("the unknown bucket requires alpha > 0")
        if not isinstance(counts, Mapping) or not counts:
            raise ValueError("unigram counts must be a nonempty mapping")
        for word, count in counts.items():
            if normalize_candidate_token(word) != word or type(count) is not int or count <= 0:
                raise ValueError("unigram counts require normalized words and positive integers")
        self._counts = MappingProxyType(dict(counts))
        self._vocabulary = frozenset(counts)
        self._total_tokens = sum(counts.values())
        self._alpha = alpha
        self._unknown_policy = unknown_policy
        support_counts = dict(counts)
        if unknown_policy == "bucket":
            support_counts[self.UNKNOWN_TOKEN] = 0
        self._logs = normalize_logs(smoothed_log_weights(support_counts, alpha))

    @classmethod
    def fit(cls, tokens: Iterable[str], *, alpha: float = 0, unknown_policy: str = "zero") -> "UnigramLanguageModel":
        if isinstance(tokens, (str, bytes)):
            raise TypeError("tokens must be an iterable of token strings")
        return cls(Counter(normalize_candidate_token(word) for word in tokens),
                   alpha=alpha, unknown_policy=unknown_policy)

    @property
    def counts(self) -> Mapping[str, int]:
        return self._counts

    @property
    def vocabulary(self) -> frozenset[str]:
        return self._vocabulary

    @property
    def vocabulary_size(self) -> int:
        return len(self._vocabulary)

    @property
    def support(self) -> frozenset[str]:
        return frozenset(self._logs)

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    def log_probability(self, word: str) -> float:
        if not isinstance(word, str):
            raise TypeError("word must be a string")
        normalized = normalize_word(word)
        return self._logs.get(normalized, self._logs.get(self.UNKNOWN_TOKEN, ZERO_LOG))

    def probability(self, word: str) -> float:
        return exp(self.log_probability(word))

    def to_dict(self) -> dict:
        return {"schema_version": 1, "alpha": self._alpha, "unknown_policy": self._unknown_policy,
                "counts": dict(self._counts), "vocabulary": sorted(self.vocabulary)}

    @classmethod
    def from_dict(cls, value: dict) -> "UnigramLanguageModel":
        if (not isinstance(value, dict) or set(value) !=
                {"schema_version", "alpha", "unknown_policy", "counts", "vocabulary"}
                or type(value["schema_version"]) is not int or value["schema_version"] != 1):
            raise ValueError("incompatible unigram schema")
        model = cls(value["counts"], alpha=value["alpha"], unknown_policy=value["unknown_policy"])
        if value["vocabulary"] != sorted(model.vocabulary):
            raise ValueError("artifact vocabulary does not match unigram counts")
        return model
