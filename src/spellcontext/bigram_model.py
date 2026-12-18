"""Sentence-bounded add-alpha bigram model with a frozen lexical vocabulary."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from math import exp, log
from types import MappingProxyType

from ._probability import finite_number, log_sum_exp
from .candidate_generator import normalize_candidate_token

START = "<s>"
END = "</s>"
UNKNOWN = "<unk>"


def _vocabulary(words: Iterable[str]) -> frozenset[str]:
    if isinstance(words, (str, bytes)):
        raise TypeError("vocabulary must be an iterable of words")
    result = frozenset(normalize_candidate_token(word) for word in words)
    if not result:
        raise ValueError("vocabulary must contain at least one word")
    return result


class BigramLanguageModel:
    """Predict a lexical word, the unknown outcome, or end-of-sentence.

    The start symbol only conditions predictions. The end symbol only occurs
    as an outcome. Lexical unigram counts exclude both boundary markers.
    """

    def __init__(self, vocabulary: Iterable[str], counts: Mapping[str, Mapping[str, int]], *, alpha: float) -> None:
        self._vocabulary = _vocabulary(vocabulary)
        self._alpha = finite_number(alpha, "alpha")
        if self._alpha <= 0:
            raise ValueError("bigram alpha must be strictly positive")
        self._support = self._vocabulary | {END, UNKNOWN}
        rows = {}
        incoming: Counter[str] = Counter()
        outgoing: dict[str, int] = {}
        contexts = self._vocabulary | {START, UNKNOWN}
        if not isinstance(counts, Mapping):
            raise ValueError("bigram counts must be a mapping")
        for context, row in counts.items():
            if (context not in contexts or not isinstance(row, Mapping) or not row
                    or any(word not in self._support or type(count) is not int or count <= 0
                           for word, count in row.items())
                    or (context == START and END in row)):
                raise ValueError("invalid bigram count row")
            rows[context] = MappingProxyType(dict(row))
            incoming.update(row)
            outgoing[context] = sum(row.values())
        if (not outgoing.get(START) or outgoing[START] != incoming[END]
                or any(outgoing.get(word, 0) != incoming[word] for word in self._vocabulary | {UNKNOWN})):
            raise ValueError("bigram counts do not balance across sentence boundaries")
        self._counts = MappingProxyType(rows)
        self._unigrams = MappingProxyType({word: count for word, count in incoming.items() if word != END})
        self._outgoing = outgoing
        self._log_alpha = log(self._alpha)
        self._log_support = log(len(self._support))
        log_smoothing = self._log_alpha + self._log_support
        self._denominators = {context: log_sum_exp((log(total), log_smoothing))
                              for context, total in outgoing.items()}

    @classmethod
    def fit(
        cls, sentences: Iterable[Iterable[str]], vocabulary: Iterable[str], *, alpha: float = 0.1,
    ) -> "BigramLanguageModel":
        """Fit from token sequences; skip empty sentences and map outside words to UNK."""
        if isinstance(sentences, (str, bytes)):
            raise TypeError("sentences must be an iterable of token sequences")
        words = _vocabulary(vocabulary)
        rows: dict[str, Counter[str]] = defaultdict(Counter)
        for sentence in sentences:
            if isinstance(sentence, (str, bytes)):
                raise TypeError("each sentence must be a token sequence")
            normalized = [normalize_candidate_token(token) for token in sentence]
            if normalized:
                previous = START
                for word in normalized:
                    current = word if word in words else UNKNOWN
                    rows[previous][current] += 1
                    previous = current
                rows[previous][END] += 1
        return cls(words, rows, alpha=alpha)

    @property
    def vocabulary(self) -> frozenset[str]:
        return self._vocabulary

    @property
    def support(self) -> frozenset[str]:
        return self._support

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def unigram_counts(self) -> Mapping[str, int]:
        return self._unigrams

    @property
    def bigram_counts(self) -> Mapping[str, Mapping[str, int]]:
        return self._counts

    @property
    def sentence_count(self) -> int:
        return self._outgoing[START]

    def _token(self, token: str, boundary: str) -> str:
        if token in (boundary, UNKNOWN):
            return token
        if token in (START, END):
            raise ValueError(f"{token} is invalid in this position")
        word = normalize_candidate_token(token)
        return word if word in self._vocabulary else UNKNOWN

    def log_probability(self, word: str, previous: str) -> float:
        """Return log P(word | previous). A context with zero counts is uniform."""
        outcome = self._token(word, END)
        context = self._token(previous, START)
        if context not in self._denominators:
            return -self._log_support
        count = self._counts[context].get(outcome, 0)
        numerator = log_sum_exp((log(count), self._log_alpha)) if count else self._log_alpha
        return min(0.0, numerator - self._denominators[context])

    def probability(self, word: str, previous: str) -> float:
        return exp(self.log_probability(word, previous))

    def to_dict(self) -> dict:
        return {"schema_version": 1, "alpha": self.alpha, "vocabulary": sorted(self.vocabulary),
                "bigram_counts": {key: dict(row) for key, row in self.bigram_counts.items()}}

    @classmethod
    def from_dict(cls, value: dict) -> "BigramLanguageModel":
        if (not isinstance(value, dict) or set(value) != {"schema_version", "alpha", "vocabulary", "bigram_counts"}
                or type(value["schema_version"]) is not int or value["schema_version"] != 1
                or not isinstance(value["vocabulary"], list)):
            raise ValueError("incompatible bigram schema")
        model = cls(value["vocabulary"], value["bigram_counts"], alpha=value["alpha"])
        if value["vocabulary"] != sorted(model.vocabulary):
            raise ValueError("bigram artifact vocabulary must be sorted and normalized")
        return model
