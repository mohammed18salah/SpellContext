"""Retrieve all vocabulary candidates within a unit-cost edit radius of two."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from .datasets import ASCII_WORD, normalize_word
from .edit_distance import bounded_damerau_levenshtein_distance


@dataclass(frozen=True, slots=True)
class Candidate:
    word: str
    edit_distance: int


class CandidateGenerator:
    """Snapshot an external vocabulary and index signatures from up to two deletions."""

    def __init__(self, vocabulary: Iterable[str], *, max_distance: int = 2) -> None:
        if not isinstance(max_distance, int) or isinstance(max_distance, bool):
            raise TypeError("max_distance must be an integer")
        if not 0 <= max_distance <= 2:
            raise ValueError("max_distance must be 0, 1, or 2")
        if isinstance(vocabulary, (str, bytes)) or not isinstance(vocabulary, Iterable):
            raise TypeError("vocabulary must be an iterable of words")
        self._max_distance = max_distance
        self._vocabulary = frozenset(normalize_candidate_token(word) for word in vocabulary)
        postings: dict[str, list[str]] = defaultdict(list)
        for word in sorted(self._vocabulary):
            for signature in _deletion_signatures(word, max_distance):
                postings[signature].append(word)
        self._postings = postings

    @property
    def vocabulary(self) -> frozenset[str]:
        """The immutable, normalized vocabulary used by this generator."""
        return self._vocabulary

    @property
    def max_distance(self) -> int:
        return self._max_distance

    def index_statistics(self) -> dict[str, int]:
        """Report vocabulary size and posting counts without exposing the index."""
        sizes = [len(words) for words in self._postings.values()]
        return {"vocabulary_size": len(self._vocabulary), "signature_count": len(sizes),
                "posting_count": sum(sizes), "largest_posting_list": max(sizes, default=0)}

    def generate(self, observed: str, *, include_original: bool = False) -> list[Candidate]:
        """Return matches with exact distance, sorted by (edit distance, word).

        An empty query can match short vocabulary words. The normalized query
        itself is included only on request and only if it is in the vocabulary.
        """
        if not isinstance(include_original, bool):
            raise TypeError("include_original must be a boolean")
        query = normalize_candidate_token(observed, allow_empty=True)
        seen: set[str] = set()
        candidates = []
        for signature in _deletion_signatures(query, self._max_distance):
            for word in self._postings.get(signature, ()):
                if word in seen:
                    continue
                seen.add(word)
                if word == query and not include_original:
                    continue
                if abs(len(query) - len(word)) > self._max_distance:
                    continue
                distance = bounded_damerau_levenshtein_distance(query, word, self._max_distance)
                if distance is not None:
                    candidates.append(Candidate(word, distance))
        return sorted(candidates, key=lambda candidate: (candidate.edit_distance, candidate.word))


def normalize_candidate_token(word: str, *, allow_empty: bool = False) -> str:
    """Use Phase 2 normalization and validate the resulting single token."""
    if not isinstance(word, str):
        raise TypeError("tokens must be strings")
    normalized = normalize_word(word)
    if not (ASCII_WORD.fullmatch(normalized) or (allow_empty and not normalized)):
        raise ValueError("tokens must contain lowercase English letters after normalization")
    return normalized


def _deletion_signatures(word: str, depth: int) -> Iterator[str]:
    """Yield distinct subsequences at deletion depth 0 through depth."""
    layer = {word}
    yield word
    for _ in range(min(depth, len(word))):
        layer = {value[:i] + value[i + 1:] for value in layer for i in range(len(value))}
        yield from layer
