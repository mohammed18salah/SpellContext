"""A normalized positional spelling channel with exact path marginalization."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from math import exp, log, log1p
from string import ascii_lowercase
from types import MappingProxyType

from ._probability import ZERO_LOG, finite_number, log_sum_exp, normalize_logs, smoothed_log_weights
from .candidate_generator import normalize_candidate_token
from .edit_alignment import OPERATIONS, Edit, iter_edits, one_edit_paths, replay_edits, shortest_edit_script


@dataclass(frozen=True, slots=True)
class ErrorModelConfig:
    alpha: float = 1.0
    max_distance: int = 2
    alphabet: str = ascii_lowercase
    identity_probability: float = 0.0

    def __post_init__(self) -> None:
        alpha = finite_number(self.alpha, "error alpha")
        identity = finite_number(self.identity_probability, "identity probability")
        if alpha <= 0 or not 0 <= identity < 1:
            raise ValueError("use positive error alpha and identity_probability in [0, 1)")
        if type(self.max_distance) is not int or self.max_distance not in (1, 2):
            raise ValueError("channel radius must be 1 or 2")
        if (not isinstance(self.alphabet, str) or len(self.alphabet) < 2
                or len(set(self.alphabet)) != len(self.alphabet)
                or not set(self.alphabet) <= set(ascii_lowercase)):
            raise ValueError("alphabet must contain at least two distinct lowercase English letters")
        object.__setattr__(self, "alphabet", "".join(sorted(self.alphabet)))
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "identity_probability", identity)


@dataclass(frozen=True, slots=True)
class ErrorTrainingStats:
    used: int
    identical: int
    beyond_radius: int

    @property
    def seen(self) -> int:
        return self.used + self.identical + self.beyond_radius


class ErrorModel:
    """Fit from (intended, observed) pairs and evaluate P(observed | intended).

    The second-step event distribution excludes paths returning to the intended
    word. A separate, user-supplied identity mixture defaults to zero.
    """

    def __init__(
        self, config: ErrorModelConfig, statistics: ErrorTrainingStats, *,
        budgets: Mapping[str, int], operations: Mapping[str, int],
        insertions: Mapping[str, int], substitutions: Mapping[str, Mapping[str, int]],
    ) -> None:
        self._config = config
        self._statistics = statistics
        alphabet = config.alphabet
        budget_keys = tuple(str(k) for k in range(1, config.max_distance + 1))
        self._budgets = _counts(budgets, budget_keys)
        self._operations = _counts(operations, OPERATIONS)
        self._insertions = _counts(insertions, alphabet)
        if not isinstance(substitutions, Mapping) or not substitutions.keys() <= set(alphabet):
            raise ValueError("invalid substitution source symbols")
        self._substitutions = {
            source: _counts(substitutions.get(source, {}), _other_letters(alphabet, source))
            for source in alphabet
        }
        if (any(type(value) is not int or value < 0 for value in asdict(statistics).values())
                or statistics.used != sum(self._budgets.values())
                or sum(int(k) * count for k, count in self._budgets.items()) != sum(self._operations.values())
                or sum(self._insertions.values()) != self._operations["insertion"]
                or sum(sum(row.values()) for row in self._substitutions.values()) != self._operations["substitution"]):
            raise ValueError("inconsistent counts or training statistics")

        self._budget_logs = normalize_logs(smoothed_log_weights(self._budgets, config.alpha))
        self._operation_weights = smoothed_log_weights(self._operations, config.alpha)
        self._insertion_logs = normalize_logs(smoothed_log_weights(self._insertions, config.alpha))
        self._substitution_logs = {
            source: normalize_logs(smoothed_log_weights(row, config.alpha))
            for source, row in self._substitutions.items()
        }
        self._other_insertion = _complement_logs(self._insertion_logs)
        self._other_substitution = {
            source: _complement_logs(row) for source, row in self._substitution_logs.items()
        }

    @property
    def config(self) -> ErrorModelConfig:
        return self._config

    @property
    def training_stats(self) -> ErrorTrainingStats:
        return self._statistics

    @property
    def operation_counts(self) -> Mapping[str, int]:
        return MappingProxyType(self._operations)

    @property
    def edit_budget_counts(self) -> Mapping[str, int]:
        return MappingProxyType(self._budgets)

    @property
    def substitution_counts(self) -> dict[str, dict[str, int]]:
        """Directed confusion matrix. The diagonal has no substitution events."""
        return {source: dict(row) for source, row in self._substitutions.items()}

    def learned_distributions(self) -> dict:
        """Expose normalized event factors for diagnostics, separate from word likelihood."""
        return {
            "edit_budget": {key: exp(value) for key, value in self._budget_logs.items()},
            "operation_all_types_legal": {key: exp(value)
                                          for key, value in normalize_logs(self._operation_weights).items()},
            "insertion_character": {key: exp(value) for key, value in self._insertion_logs.items()},
            "substitution_character": {
                source: {key: exp(value) for key, value in row.items()}
                for source, row in self._substitution_logs.items()
            },
        }

    @classmethod
    def fit(cls, pairs: Iterable[tuple[str, str]], config: ErrorModelConfig | None = None) -> "ErrorModel":
        config = config if config is not None else ErrorModelConfig()
        budgets, operations, insertions = Counter(), Counter(), Counter()
        substitutions = defaultdict(Counter)
        used = identical = beyond = 0
        for pair in pairs:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("training rows must be (intended, observed) pairs")
            intended, observed = pair
            intended = _word(intended, config.alphabet)
            observed = _word(observed, config.alphabet, allow_empty=True)
            script = shortest_edit_script(intended, observed, alphabet=config.alphabet,
                                          max_distance=config.max_distance)
            if script is None:
                beyond += 1
                continue
            if not script:
                identical += 1
                continue
            if replay_edits(intended, script) != observed:
                raise RuntimeError("training alignment does not reproduce the observed spelling")
            used += 1
            budgets[str(len(script))] += 1
            for edit in script:
                operations[edit.operation] += 1
                if edit.operation == "insertion":
                    insertions[edit.inserted] += 1
                elif edit.operation == "substitution":
                    substitutions[edit.removed][edit.inserted] += 1
        return cls(config, ErrorTrainingStats(used, identical, beyond), budgets=budgets, operations=operations,
                   insertions=insertions, substitutions=substitutions)

    def log_likelihood(self, observed: str, intended: str) -> float:
        intended = _word(intended, self.config.alphabet)
        observed = _word(observed, self.config.alphabet, allow_empty=True)
        identity = self.config.identity_probability
        if intended == observed:
            return log(identity) if identity else ZERO_LOG
        if abs(len(intended) - len(observed)) > self.config.max_distance:
            return ZERO_LOG

        first_logs, _ = self._position_logs(intended)
        one_step = log_sum_exp(self._event_log(edit, first_logs) for edit in one_edit_paths(intended, observed))
        terms = [self._budget_logs["1"] + one_step]
        if self.config.max_distance == 2:
            terms.append(self._budget_logs["2"] + self._two_step_log(intended, observed, first_logs))
        return log1p(-identity) + log_sum_exp(terms)

    def likelihood(self, observed: str, intended: str) -> float:
        return exp(self.log_likelihood(observed, intended))

    def _position_logs(self, word: str) -> tuple[dict[str, float], dict[str, int]]:
        length = len(word)
        sizes = {
            "insertion": length + 1, "deletion": length, "substitution": length,
            "transposition": sum(left != right for left, right in zip(word, word[1:])),
        }
        legal = normalize_logs({kind: self._operation_weights[kind] for kind, size in sizes.items() if size})
        return {kind: weight - log(sizes[kind]) for kind, weight in legal.items()}, sizes

    def _event_log(self, edit: Edit, positions: dict[str, float]) -> float:
        weight = positions[edit.operation]
        if edit.operation == "insertion":
            return weight + self._insertion_logs[edit.inserted]
        if edit.operation == "substitution":
            return weight + self._substitution_logs[edit.removed][edit.inserted]
        return weight

    def _two_step_log(self, intended: str, observed: str, first_logs: dict[str, float]) -> float:
        paths = []
        for first in iter_edits(intended, self.config.alphabet):
            intermediate = first.apply(intended)
            second_paths = tuple(one_edit_paths(intermediate, observed))
            if not second_paths:
                continue
            positions, sizes = self._position_logs(intermediate)
            return_paths = tuple(one_edit_paths(intermediate, intended))
            allowed = self._nonreturn_log(return_paths, positions, sizes)
            second = log_sum_exp(self._event_log(edit, positions) for edit in second_paths)
            paths.append(self._event_log(first, first_logs) + second - allowed)
        return log_sum_exp(paths)

    def _nonreturn_log(self, blocked: tuple[Edit, ...], positions: dict[str, float], sizes: dict[str, int]) -> float:
        # Reversal events all have the same type. Sum remaining mass directly
        # so a near-certain reversal does not cause subtraction cancellation.
        kind = blocked[0].operation
        terms = [weight + log(sizes[op]) for op, weight in positions.items() if op != kind]
        free_positions = sizes[kind] - len(blocked)
        if free_positions:
            terms.append(positions[kind] + log(free_positions))
        if kind == "insertion":
            terms.extend(positions[kind] + self._other_insertion[edit.inserted] for edit in blocked)
        elif kind == "substitution":
            terms.extend(positions[kind] + self._other_substitution[edit.removed][edit.inserted] for edit in blocked)
        return log_sum_exp(terms)

    def to_dict(self) -> dict:
        return {"schema_version": 1, "config": asdict(self.config), "training_stats": asdict(self.training_stats),
                "budgets": dict(self._budgets), "operations": dict(self._operations),
                "insertions": dict(self._insertions), "substitutions": self.substitution_counts}

    @classmethod
    def from_dict(cls, value: dict) -> "ErrorModel":
        if (not isinstance(value, dict) or set(value) !=
                {"schema_version", "config", "training_stats", "budgets", "operations", "insertions", "substitutions"}
                or type(value["schema_version"]) is not int or value["schema_version"] != 1):
            raise ValueError("incompatible error model schema")
        try:
            return cls(ErrorModelConfig(**value["config"]), ErrorTrainingStats(**value["training_stats"]),
                       budgets=value["budgets"], operations=value["operations"],
                       insertions=value["insertions"], substitutions=value["substitutions"])
        except TypeError as error:
            raise ValueError("invalid error model artifact") from error


def _word(word: str, alphabet: str, *, allow_empty: bool = False) -> str:
    normalized = normalize_candidate_token(word, allow_empty=allow_empty)
    if set(normalized) - set(alphabet):
        raise ValueError("token contains letters outside the error model alphabet")
    return normalized


def _counts(values: Mapping[str, int], keys: Iterable[str]) -> dict[str, int]:
    allowed = tuple(keys)
    if (not isinstance(values, Mapping) or not values.keys() <= set(allowed)
            or any(type(count) is not int or count < 0 for count in values.values())):
        raise ValueError("invalid error model count table")
    return {key: values.get(key, 0) for key in allowed}


def _other_letters(alphabet: str, source: str) -> tuple[str, ...]:
    return tuple(letter for letter in alphabet if letter != source)


def _complement_logs(distribution: dict[str, float]) -> dict[str, float]:
    return {symbol: log_sum_exp(weight for other, weight in distribution.items() if other != symbol)
            for symbol in distribution}
