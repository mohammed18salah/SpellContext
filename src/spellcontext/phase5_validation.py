"""Paired validation, durable per-observation caching, and scientific summaries."""

from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
import json
from math import ceil, isfinite
from pathlib import Path
import sqlite3
from statistics import fmean, median
from time import perf_counter

from .edit_distance import damerau_levenshtein_distance


@dataclass(frozen=True, slots=True)
class Pair:
    pair_id: str
    observed: str
    target: str


def _timings(values):
    values = sorted(values)
    if not values:
        return {"count": 0, "mean_ms": None, "median_ms": None, "p95_ms": None}
    return {"count": len(values), "mean_ms": fmean(values), "median_ms": median(values),
            "p95_ms": values[ceil(0.95 * len(values)) - 1]}


def timing_report(results):
    """Summarize cold timings as measured once per distinct observed form."""
    return {name: _timings(result["latency_ms"][name] for result in results)
            for name in ("candidates", "M0_scoring", "M1_scoring", "M0_prediction", "M1_prediction", "paired")}


class Checkpoint:
    """SQLite checkpoint keyed by observed spelling and a complete run fingerprint."""

    def __init__(self, path: Path, fingerprint: str):
        self.path = path
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("PRAGMA trusted_schema=OFF")
            shapes = dict(connection.execute(
                "SELECT name,type FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%'"
            ))
            if shapes and shapes != {"identity": "table", "queries": "table"}:
                raise ValueError("unexpected validation checkpoint schema")
            if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("validation checkpoint integrity check failed")
            connection.execute("BEGIN IMMEDIATE")
            if not shapes:
                connection.execute("CREATE TABLE identity (fingerprint TEXT NOT NULL)")
                connection.execute("INSERT INTO identity VALUES (?)", (fingerprint,))
                connection.execute("CREATE TABLE queries (observed TEXT PRIMARY KEY, result TEXT NOT NULL)")
            if connection.execute("SELECT fingerprint FROM identity").fetchall() != [(fingerprint,)]:
                raise ValueError("checkpoint does not match the model, code, configuration, and development data")
            self.results = {word: json.loads(body) for word, body in connection.execute("SELECT observed,result FROM queries")}

    def store(self, observed, result):
        body = json.dumps(result, sort_keys=True, allow_nan=False)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("INSERT INTO queries VALUES (?, ?)", (observed, body))
        self.results[observed] = result


class PairedPredictor:
    """Run the existing score functions once over the same retrieved candidates."""

    def __init__(self, generator, corrector, pairs):
        self.generator = generator
        self.corrector = corrector
        self.targets = defaultdict(set)
        for pair in pairs:
            self.targets[pair.observed].add(pair.target)

    def score(self, observed):
        start = perf_counter()
        candidates = self.generator.generate(observed, include_original=False)
        retrieved = perf_counter()
        m0 = self.corrector.rank_candidates(observed, candidates, mode="M0")
        after_m0 = perf_counter()
        m1 = self.corrector.rank_candidates(observed, candidates, mode="M1")
        after_m1 = perf_counter()

        def record(rows, targets):
            ranked = [row for row in rows if isfinite(row.log_score)]
            return {"top3": [asdict(row) for row in ranked[:3]],
                    "target_scores": {row.word: asdict(row) for row in ranked if row.word in targets}}

        targets = self.targets[observed]
        return {
            "candidate_count": len(candidates),
            "retrieved_targets": sorted(candidate.word for candidate in candidates if candidate.word in targets),
            "M0": record(m0, targets), "M1": record(m1, targets),
            "latency_ms": {
                "candidates": (retrieved - start) * 1000,
                "M0_scoring": (after_m0 - retrieved) * 1000,
                "M1_scoring": (after_m1 - after_m0) * 1000,
                "M0_prediction": (after_m0 - start) * 1000,
                "M1_prediction": (retrieved - start + after_m1 - after_m0) * 1000,
                "paired": (after_m1 - start) * 1000,
            },
        }


def prediction_rows(pairs, cached, vocabulary, train_observed):
    target_sets = defaultdict(set)
    for pair in pairs:
        target_sets[pair.observed].add(pair.target)
    rows = []
    for pair in sorted(pairs, key=lambda value: value.pair_id):
        scored = cached[pair.observed]
        distance = damerau_levenshtein_distance(pair.observed, pair.target)
        covered = pair.target in scored["retrieved_targets"]
        in_vocab = pair.target in vocabulary
        row = {
            **asdict(pair), "edit_distance": distance, "target_in_vocabulary": in_vocab,
            "beyond_radius": distance > 2, "eligible_retrieval_failure": in_vocab and distance <= 2 and not covered,
            "candidate_count": scored["candidate_count"], "covered": covered,
            "unseen_observed_in_train": pair.observed not in train_observed,
            "ambiguous_within_validation": len(target_sets[pair.observed]) > 1,
            "cold_inference_ms": scored["latency_ms"],
        }
        for name in ("M0", "M1"):
            top = scored[name]["top3"]
            gold = scored[name]["target_scores"].get(pair.target)
            row.update({
                f"{name}_top3": [candidate["word"] for candidate in top],
                f"{name}_top1_correct": bool(top and top[0]["word"] == pair.target),
                f"{name}_top3_correct": any(candidate["word"] == pair.target for candidate in top),
                f"{name}_target_rank": gold["rank"] if gold else None,
                f"{name}_target_score": gold, f"{name}_winner_score": top[0] if top else None,
            })
        row["failure_category"] = _failure_category(row)
        rows.append(row)
    return rows


def _failure_category(row):
    if row["beyond_radius"] and not row["target_in_vocabulary"]:
        return "OOV and beyond radius"
    if not row["target_in_vocabulary"]:
        return "out of vocabulary"
    if row["beyond_radius"]:
        return "beyond radius"
    if row["eligible_retrieval_failure"]:
        return "eligible retrieval failure"
    return "M1 correct" if row["M1_top1_correct"] else "retrieved but M1 ranked lower"


def metrics_for(rows, cached):
    covered = [row for row in rows if row["covered"]]

    def rate(count, denominator):
        return {"count": count, "denominator": denominator,
                "percent": 100 * count / denominator if denominator else None}

    def count(key, subset):
        return sum(row[key] for row in subset)

    n = len(rows)
    diagnostics = {
        "candidate_coverage": rate(len(covered), n),
        "beyond_distance_2": rate(count("beyond_radius", rows), n),
        "out_of_vocabulary": rate(sum(not row["target_in_vocabulary"] for row in rows), n),
        "oov_beyond_overlap": rate(sum(not row["target_in_vocabulary"] and row["beyond_radius"] for row in rows), n),
        "eligible_retrieval_failure": rate(count("eligible_retrieval_failure", rows), n),
        "empty_candidates": rate(sum(row["candidate_count"] == 0 for row in rows), n),
    }
    models = {name: {metric: rate(count(f"{name}_{metric}_correct", rows), n) for metric in ("top1", "top3")}
              for name in ("M0", "M1")}
    for name in models:
        models[name].update({f"{metric}_covered": rate(count(f"{name}_{metric}_correct", covered), len(covered))
                             for metric in ("top1", "top3")})
    deltas = {key: (models["M1"][key]["percent"] - models["M0"][key]["percent"]
                    if models["M0"][key]["denominator"] else None) for key in models["M0"]}
    agreement = {
        "both_correct": sum(row["M0_top1_correct"] and row["M1_top1_correct"] for row in rows),
        "M1_only_correct": sum(not row["M0_top1_correct"] and row["M1_top1_correct"] for row in rows),
        "M0_only_correct": sum(row["M0_top1_correct"] and not row["M1_top1_correct"] for row in rows),
        "both_wrong": sum(not row["M0_top1_correct"] and not row["M1_top1_correct"] for row in rows),
    }
    return {"pairs": n, "models": models, "M1_minus_M0_percentage_points": deltas, "diagnostics": diagnostics,
            "mean_candidate_count": fmean(row["candidate_count"] for row in rows) if n else None,
            "top1_agreement_counts": agreement,
            "latency_unique_observed": timing_report([cached[word] for word in sorted({row["observed"] for row in rows})])}


def error_examples(rows):
    """Pick stable, genuine examples, with categories that can overlap."""
    categories = {
        "M0 wrong, M1 correct": lambda row: not row["M0_top1_correct"] and row["M1_top1_correct"],
        "M0 correct, M1 wrong": lambda row: row["M0_top1_correct"] and not row["M1_top1_correct"],
        "both wrong": lambda row: not row["M0_top1_correct"] and not row["M1_top1_correct"],
        "outside vocabulary": lambda row: not row["target_in_vocabulary"],
        "beyond two edits": lambda row: row["beyond_radius"],
        "ambiguous within validation": lambda row: row["ambiguous_within_validation"],
        "retrieved but outside either Top-3": lambda row: row["covered"] and (
            not row["M0_top3_correct"] or not row["M1_top3_correct"]),
    }
    matched = {name: [row for row in rows if predicate(row)] for name, predicate in categories.items()}
    examples = [{"example_category": name, **row} for name, members in matched.items() for row in members[:5]]
    return examples, {name: len(members) for name, members in matched.items()}
