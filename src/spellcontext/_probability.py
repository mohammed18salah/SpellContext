"""Numerical helpers for finite categorical models."""

from collections.abc import Iterable, Mapping
from math import exp, fsum, inf, isfinite, log
from typing import TypeVar

ZERO_LOG = -inf
Key = TypeVar("Key")


def finite_number(value: int | float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def log_sum_exp(values: Iterable[float]) -> float:
    terms = tuple(values)
    maximum = max(terms, default=ZERO_LOG)
    if maximum == ZERO_LOG:
        return ZERO_LOG
    return maximum + log(fsum(exp(value - maximum) for value in terms))


def smoothed_log_weights(counts: Mapping[Key, int], alpha: float) -> dict[Key, float]:
    log_alpha = log(alpha) if alpha else ZERO_LOG
    return {key: log_sum_exp((log(count) if count else ZERO_LOG, log_alpha))
            for key, count in counts.items()}


def normalize_logs(weights: Mapping[Key, float]) -> dict[Key, float]:
    normalizer = log_sum_exp(weights.values())
    return {key: weight - normalizer for key, weight in weights.items()}
