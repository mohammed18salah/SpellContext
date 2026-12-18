"""Replayable unrestricted edit scripts for the baseline's radius of at most two."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from string import ascii_lowercase

from .edit_distance import bounded_damerau_levenshtein_distance

OPERATIONS = ("insertion", "deletion", "substitution", "transposition")


@dataclass(frozen=True, slots=True)
class Edit:
    operation: str
    position: int
    removed: str
    inserted: str

    def apply(self, word: str) -> str:
        end = self.position + len(self.removed)
        if not 0 <= self.position <= end <= len(word) or word[self.position:end] != self.removed:
            raise ValueError("edit does not match the source at its position")
        return word[:self.position] + self.inserted + word[end:]


def replay_edits(source: str, edits: Iterable[Edit]) -> str:
    for edit in edits:
        source = edit.apply(source)
    return source


def iter_edits(word: str, alphabet: str) -> Iterator[Edit]:
    """Enumerate legal positional events, including distinct sites with the same outcome."""
    for i in range(len(word) + 1):
        for symbol in alphabet:
            yield Edit("insertion", i, "", symbol)
    for i, symbol in enumerate(word):
        yield Edit("deletion", i, symbol, "")
    for i, original in enumerate(word):
        for symbol in alphabet:
            if symbol != original:
                yield Edit("substitution", i, original, symbol)
    for i, (left, right) in enumerate(zip(word, word[1:])):
        if left != right:
            yield Edit("transposition", i, left + right, right + left)


def one_edit_paths(source: str, target: str) -> Iterator[Edit]:
    """Return all single positional events yielding target, without alphabet expansion."""
    gap = len(target) - len(source)
    if gap not in (-1, 0, 1):
        return
    if gap:
        shorter = min(len(source), len(target))
        prefix = next((i for i, (a, b) in enumerate(zip(source, target)) if a != b), shorter)
        suffix = next((i for i, (a, b) in enumerate(zip(reversed(source), reversed(target))) if a != b), shorter)
        for i in range(shorter - suffix, prefix + 1):
            if gap == 1:
                yield Edit("insertion", i, "", target[i])
            else:
                yield Edit("deletion", i, source[i], "")
        return
    mismatch = list(islice((i for i, (a, b) in enumerate(zip(source, target)) if a != b), 3))
    if len(mismatch) == 1:
        i = mismatch[0]
        yield Edit("substitution", i, source[i], target[i])
    elif len(mismatch) == 2:
        i, j = mismatch
        if j == i + 1 and source[i:j + 1] == target[i:j + 1][::-1]:
            yield Edit("transposition", i, source[i:j + 1], target[i:j + 1])


def shortest_edit_script(
    source: str, target: str, *, alphabet: str = ascii_lowercase, max_distance: int = 2,
) -> tuple[Edit, ...] | None:
    """Find the first shortest legal script in operation, position, and character order."""
    if type(max_distance) is not int or not 1 <= max_distance <= 2:
        raise ValueError("alignment radius must be 1 or 2")
    distance = bounded_damerau_levenshtein_distance(source, target, max_distance)
    if set(source + target) - set(alphabet):
        raise ValueError("alignment words contain letters outside the alphabet")
    if distance is None:
        return None
    if distance == 0:
        return ()
    if distance == 1:
        return (next(one_edit_paths(source, target)),)
    for first in iter_edits(source, "".join(sorted(set(alphabet)))):
        second = next(one_edit_paths(first.apply(source), target), None)
        if second is not None:
            return first, second
    raise RuntimeError("no script found for the unrestricted distance of two")
