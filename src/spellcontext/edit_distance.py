"""Unrestricted unit-cost Damerau–Levenshtein distance (Lowrance–Wagner)."""

from bisect import bisect_left
from collections import defaultdict


def damerau_levenshtein_distance(source: str, target: str) -> int:
    """Return the minimum number of edits, including adjacent transpositions.

    Strings are compared as supplied, by Unicode code point. Case conversion
    and application-specific normalization belong to the caller.
    """
    _validate_strings(source, target)
    if source == target:
        return 0
    if not source or not target:
        return max(len(source), len(target))
    rows = _prefix_costs(source, target, max(len(source), len(target)))
    return rows[-1][len(target)]


def bounded_damerau_levenshtein_distance(source: str, target: str, max_distance: int) -> int | None:
    """Return the exact distance if it is at most max_distance, else None."""
    _validate_strings(source, target)
    if not isinstance(max_distance, int) or isinstance(max_distance, bool):
        raise TypeError("max_distance must be an integer")
    if max_distance < 0:
        raise ValueError("max_distance must be nonnegative")
    if abs(len(source) - len(target)) > max_distance:
        return None
    if source == target:
        return 0
    if not source or not target:
        return max(len(source), len(target))
    distance = _prefix_costs(source, target, max_distance)[-1][len(target)]
    return distance if distance <= max_distance else None


def distance_matrix(source: str, target: str) -> list[list[int]]:
    """Return exact prefix distances, including the empty-prefix row and column."""
    _validate_strings(source, target)
    rows = _prefix_costs(source, target, max(len(source), len(target)))
    return [list(row.values()) for row in rows]


def _validate_strings(source: str, target: str) -> None:
    if not isinstance(source, str) or not isinstance(target, str):
        raise TypeError("source and target must be strings")


def _prefix_costs(source: str, target: str, width: int) -> list[dict[int, int]]:
    """Calculate prefix costs in a diagonal band, retaining transposition anchors."""
    outside = width + 1
    positions: dict[str, list[int]] = defaultdict(list)
    for column, character in enumerate(target, 1):
        positions[character].append(column)

    last_source_row: dict[str, int] = {}
    rows = [{column: column for column in range(min(len(target), width) + 1)}]
    for i, source_char in enumerate(source, 1):
        row = {0: i} if i <= width else {}
        previous = rows[-1]
        start = max(1, i - width)
        end = min(len(target), i + width)

        # The most recent match may be left of the band. It can still be an
        # endpoint of a transposition whose anchor prefix lies inside the band.
        columns = positions.get(source_char, ())
        index = bisect_left(columns, start) if start > 1 else 0
        last_target_column = columns[index - 1] if index else 0
        for j in range(start, end + 1):
            target_char = target[j - 1]
            last_row = last_source_row.get(target_char, 0)
            last_column = last_target_column
            substitution = int(source_char != target_char)
            if not substitution:
                last_target_column = j
            best = min(
                outside,
                previous.get(j, outside) + 1,
                row.get(j - 1, outside) + 1,
                previous.get(j - 1, outside) + substitution,
            )
            if last_row and last_column:
                transposition = (
                    rows[last_row - 1].get(last_column - 1, outside)
                    + (i - last_row - 1) + 1 + (j - last_column - 1)
                )
                best = min(best, transposition)
            row[j] = best
        rows.append(row)
        last_source_row[source_char] = i
    return rows
