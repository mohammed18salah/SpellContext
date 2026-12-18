"""Paired final-test metrics over emitted predictions and traceable error evidence."""

from collections import Counter
import csv
from decimal import Decimal, localcontext
from io import StringIO
from math import ceil, comb
from statistics import fmean, median

from .candidate_generator import normalize_candidate_token
from .phase5_validation import Pair


def spelling_pairs(body):
    fields = csv.DictReader(StringIO(body.decode("utf-8"), newline=""))
    return [Pair(row["pair_id"], normalize_candidate_token(row["misspelling_normalized"]),
                 normalize_candidate_token(row["correct_normalized"])) for row in fields]


def rate(count, denominator):
    return {"count": count, "denominator": denominator, "percent": 100 * count / denominator if denominator else None}


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    return {"count": len(ordered), "mean": fmean(ordered), "median": median(ordered),
            "p95": ordered[ceil(.95 * len(ordered)) - 1], "min": ordered[0], "max": ordered[-1]}


def exact_mcnemar(fixes, regressions):
    """Two-sided exact binomial test on the discordant Top-1 pairs."""
    return float(_mcnemar_decimal(fixes, regressions))


def _mcnemar_decimal(fixes, regressions):
    if type(fixes) is not int or type(regressions) is not int or min(fixes, regressions) < 0:
        raise ValueError("discordant counts must be nonnegative integers")
    total = fixes + regressions
    numerator = 2 * sum(comb(total, i) for i in range(min(fixes, regressions) + 1))
    with localcontext() as context:
        context.prec = 32
        return min(Decimal(1), Decimal(numerator) / (1 << total))


def _repetition(rows, field):
    groups = Counter(row[field] for row in rows if field in row)
    return {"distinct": len(groups), "repeated_groups": sum(n > 1 for n in groups.values()),
            "examples_in_repeated_groups": sum(n for n in groups.values() if n > 1),
            "max_examples_per_group": max(groups.values(), default=0), "available": field in rows[0] if rows else False}


def paired_metrics(rows, baseline, improved, *, contextual=False):
    n = len(rows)
    covered = [row for row in rows if row["covered"]]

    def hit(row, model, k):
        return row["target"] in row["rankings"][model][:k]

    models = {}
    for name in (baseline, improved):
        models[name] = {f"top{k}": rate(sum(hit(row, name, k) for row in rows), n) for k in (1, 3)}
        models[name].update({f"top{k}_covered": rate(sum(hit(row, name, k) for row in covered), len(covered)) for k in (1, 3)})
    contingency = Counter((hit(row, baseline, 1), hit(row, improved, 1)) for row in rows)
    paired = {"both_correct": contingency[True, True], "fixes": contingency[False, True],
              "regressions": contingency[True, False], "both_wrong": contingency[False, False]}
    p_value = _mcnemar_decimal(paired["fixes"], paired["regressions"]) if n else None
    change = {}
    for k in (1, 3):
        old, new = (models[model][f"top{k}"]["count"] for model in (baseline, improved))
        change[f"top{k}"] = {"net_correct": new - old, "percentage_points": 100 * (new - old) / n if n else None,
                             "relative_error_reduction_percent": 100 * (new - old) / (n - old) if n > old else None}
    diagnostics = {"coverage": rate(len(covered), n), "beyond_distance_2": rate(sum(row["beyond"] for row in rows), n),
                   "out_of_vocabulary": rate(sum(row["oov"] for row in rows), n),
                   "beyond_and_oov": rate(sum(row["beyond"] and row["oov"] for row in rows), n),
                   "eligible_retrieval_failures": rate(sum(not row["covered"] and not row["beyond"] and not row["oov"] for row in rows), n),
                   "empty_candidates": rate(sum(row["candidate_count"] == 0 for row in rows), n),
                   "candidate_count": distribution(row["candidate_count"] for row in rows)}
    # Repeated test pairs share the same cold spelling lookup; reranking happens per context.
    cold = {row["observed"]: row["cold_ms"] for row in rows}
    cold_keys = next(iter(cold.values()), {}).keys()
    latency = {key: distribution(record[key] for record in cold.values()) for key in cold_keys}
    latency["cold_unit"] = "one timing per unique observed spelling in this cohort"
    if contextual:
        latency["m2_rerank_per_example"] = distribution(row["m2_rerank_ms"] for row in rows)
        latency["estimated_cold_m2_per_example"] = distribution(row["cold_ms"]["M1"] + row["m2_rerank_ms"] for row in rows)
    return {"pairs": n, "models": models, "diagnostics": diagnostics, "latency_ms": latency,
            "paired_top1": paired, "change": change,
            "statistics": {"method": "two-sided exact McNemar on Top-1", "p_value": float(p_value) if p_value is not None else None,
                           "p_value_scientific": format(p_value, ".10g") if p_value is not None else None,
                           "discordant": paired["fixes"] + paired["regressions"],
                           "assumption": "Independent paired observations; dependence can persist across shared targets or spellings.",
                           "repeated_targets": _repetition(rows, "target"), "repeated_observed_forms": _repetition(rows, "observed"),
                           "repeated_source_sentences": _repetition(rows, "sentence_id")}}


def failure_kind(row, improved):
    if row["oov"] and row["beyond"]:
        return "OOV and beyond two edits"
    if row["oov"]:
        return "OOV only"
    if row["beyond"]:
        return "Beyond two edits only"
    ranks = row["rankings"][improved]
    if not row["covered"]:
        return "Eligible retrieval miss"
    if row["target"] in ranks[:1]:
        return "Top-1 correct"
    if row["target"] in ranks[:3]:
        return "Correct in positions 2–3"
    return "Retrieved outside Top-3"


def error_analysis(rows, baseline, improved, contextual=False):
    def correct(row, model):
        return row["target"] in row["rankings"][model][:1]

    checks = {
        "fix": lambda row: not correct(row, baseline) and correct(row, improved),
        "regression": lambda row: correct(row, baseline) and not correct(row, improved),
        "both_wrong": lambda row: not correct(row, baseline) and not correct(row, improved),
        "beyond": lambda row: row["beyond"], "out_of_vocabulary": lambda row: row["oov"],
        "ranked_poorly": lambda row: row["covered"] and row["target"] not in row["rankings"][improved][:3],
        "ambiguous": lambda row: len(row["observed_targets"]) > 1,
    }
    if contextual:
        checks.update({"unresolved_context": lambda row: len(row["observed_targets"]) > 1 and row["covered"] and not correct(row, improved),
                       "acress_type_fix": lambda row: row["benchmark_targets"] > 1 and not correct(row, baseline) and correct(row, improved),
                       "literal_acress": lambda row: row["observed"] == "acress"})
    result = {}
    for label, predicate in checks.items():
        matching = [row for row in rows if predicate(row)]
        examples = []
        for row in matching[:8]:
            first = [row["rankings"][model][0] if row["rankings"][model] else None for model in (baseline, improved)]
            fact = (f"Gold {row['target']!r}, edit distance {row['edit_distance']}, covered {row['covered']}, "
                    f"Top-1 {baseline}={first[0]!r} and {improved}={first[1]!r}.")
            hypothesis = None
            if contextual and row["covered"] and first[0] != first[1]:
                hypothesis = "The observed neighboring transitions may favor a locally plausible alternative; inspect the logged score terms."
            examples.append({**row, "verified_facts": fact, "linguistic_hypothesis": hypothesis})
        result[label] = {"count": len(matching), "examples": examples}
    return result
