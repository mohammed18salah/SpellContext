"""Publish paired contextual validation evidence and scientific figures."""

from collections import Counter, defaultdict
import csv
from io import StringIO
import re

from .contextual_benchmark import BENCHMARK_LABEL
from .phase7_tuning import ALPHAS, WEIGHTS, atomic_bytes, pack_rank, ranked_indices, write_json

EVALUATION = "Contextual Validation"
ERROR_LABELS = {
    "fix": "M1 wrong, M2 correct",
    "regression": "M1 correct, M2 wrong",
    "both_correct": "Both models correct",
    "both_wrong": "Both models wrong",
    "candidate_unavailable": "Correct candidate unavailable",
    "ambiguous": "Observed form has multiple Birkbeck validation targets",
    "unresolved": "Ambiguity unresolved by the selected model",
    "matched_ambiguity": "Multiple target words appear for this spelling in benchmark contexts",
    "acress": "The observed form is acress in the selected benchmark",
}


def _csv(path, rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode("utf-8"))


def diagnose(examples, ranks, terms, covered, diagnostics, m1_top, selected_top, best):
    m1_rows, m2_rows = [], []
    counts = Counter()
    evidence = defaultdict(list)
    matched_targets = defaultdict(set)
    for example in examples:
        matched_targets[example["observed"]].add(example["target"])
    weight = best["lambda"]
    for row, candidates, context, hit, flags, m1, m2 in zip(
        examples, ranks, terms, covered, diagnostics, m1_top, selected_top, strict=True,
    ):
        target = row["target"]
        m1_correct, m2_correct = target in m1[:1], target in m2[:1]
        selected_scores = ranked_indices(candidates, context, weight)
        components = []
        debug_words = {target, *m1, *m2}
        for position, (index, total) in enumerate(selected_scores, 1):
            candidate = candidates[index]
            if candidate.word in debug_words:
                left, right = context[index]
                components.append({**pack_rank([candidate])[0], "left_log_probability": left,
                                   "right_log_probability": right, "weighted_context": weight * (left + right),
                                   "m2_log_score": total if total != float("-inf") else None, "m2_rank": position})
        quality = ("both_correct" if m1_correct else "fix") if m2_correct else (
            "regression" if m1_correct else "both_wrong")
        categories = [quality]
        if not hit:
            categories.append("candidate_unavailable")
        if len(row["validation_targets_for_observed"]) > 1:
            categories.append("ambiguous")
            if hit and not m2_correct:
                categories.append("unresolved")
        if len(matched_targets[row["observed"]]) > 1:
            categories.append("matched_ambiguity")
        if row["observed"] == "acress":
            categories.append("acress")
        chart_facts = {"example_id": row["example_id"], "target": target, "candidate_count": len(candidates),
                       "covered": hit, **flags}
        m1_rows.append({**chart_facts, "top3": m1})
        m2_rows.append({**chart_facts, "top3": m2, "score_components": components})
        counts.update(categories)
        facts = f"Target {target!r}. M1 Top-1 {m1[0] if m1 else '(none)'!r}; M2 Top-1 {m2[0] if m2 else '(none)'!r}."
        if not hit:
            facts += f" The candidate set omitted the target (OOV={flags['oov']}, beyond radius={flags['beyond_distance_2']})."
            hypothesis = None
        elif weight == 0:
            facts += " The selected weight was zero, so contextual probabilities contributed zero to the score."
            hypothesis = None
        else:
            facts += " The score components show the net contribution of the two adjacent transitions."
            if m1 and m2 and m1[0] != m2[0]:
                by_word = {score["word"]: score for score in components}
                old, new = by_word[m1[0]], by_word[m2[0]]
                prior_gap = old["log_score"] - new["log_score"]
                context_gap = new["weighted_context"] - old["weighted_context"]
                facts += (f" The new winner trailed by {prior_gap:.4f} under M1 and gained "
                          f"{context_gap:.4f} relative log-score units from the weighted context terms.")
            hypothesis = ("Two adjacent words may provide too little evidence for this spelling choice. "
                          "This is a hypothesis and would require linguistic review.") if not m2_correct else None
        item = {**row, "m1_top3": m1, "m2_top3": m2, "scores": components, "verified_facts": facts,
                "linguistic_hypothesis": hypothesis, "categories": categories}
        for category in categories:
            if len(evidence[category]) < 8 or category == "acress":
                evidence[category].append(item)
    return m1_rows, m2_rows, {key: {"meaning": label, "count": counts[key], "examples": evidence[key]}
                              for key, label in ERROR_LABELS.items()}


def probes(corrector):
    records = []
    for sentence in ("I walked acress the street.", "The farm has ten acress of land."):
        tokens = re.findall(r"[a-z]+", sentence.lower())
        position = tokens.index("acress")
        m1, m2 = corrector.compare_sentence(tokens, position)
        records.append({"sentence": sentence, "position": position,
                        "m1_top3": [row["word"] for row in pack_rank(m1) if row["log_score"] is not None][:3],
                        "m2_top3": [{**pack_rank([row.baseline])[0], "m2_score": row.log_score,
                                     "left_log_probability": row.left_log_probability,
                                     "right_log_probability": row.right_log_probability}
                                    for row in m2 if row.log_score != float("-inf")][:3]})
    return {"label": "Illustrative probes only. Excluded from all benchmark metrics.", "examples": records}


def make_charts(root, model, audit, grid, baseline, best, m2_rows, error_analysis, guard):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "axes.titleweight": "bold"})
    names = set()
    blue, rust, turquoise = "#194c78", "#9a492e", "#167b79"

    def figure(title, *, validation=True, size=(6.8, 4.1)):
        guard()
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        ax.set_title(f"{title}\n{EVALUATION}" if validation else title, loc="left", pad=11)
        return fig, ax

    def save(fig, name):
        for extension in ("png", "svg"):
            filename = f"charts/{name}.{extension}"
            fig.savefig(root / filename, dpi=300, facecolor="white")
            names.add(filename)
        plt.close(fig)

    def bars(name, title, labels, values, xlabel, *, validation=True):
        fig, ax = figure(title, validation=validation, size=(7.0, max(3.4, 1.6 + .32 * len(labels))))
        plot = ax.barh(list(labels), list(values), color=blue)
        ax.bar_label(plot, fmt="%d", padding=4, fontsize=9)
        ax.invert_yaxis()
        ax.margins(x=.22)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=.16)
        ax.set_axisbelow(True)
        save(fig, name)

    frequencies = Counter(count for row in model.bigram_counts.values() for count in row.values())
    fig, ax = figure("Bigram frequency distribution · Training", validation=False)
    counts = sorted(frequencies)
    ax.scatter(counts, [frequencies[value] for value in counts], s=15, color=blue)
    ax.set(xscale="log", yscale="log", xlabel="Occurrences per bigram (log scale)",
           ylabel="Distinct bigrams (log scale)")
    save(fig, "01_bigram_frequency_distribution")
    frequent = sorted(((count, left, right) for left, row in model.bigram_counts.items() for right, count in row.items()),
                      key=lambda row: (-row[0], row[1], row[2]))[:12]
    bars("02_most_frequent_bigrams", "Most frequent bigrams · Training",
         [f"{left} → {right}" for _, left, right in frequent], [count for count, _, _ in frequent], "Occurrences",
         validation=False)
    bars("03_benchmark_construction", "Contextual benchmark construction",
         ("Input pairs", "Eligible unique pairs", "Target occurs in validation text", "Final matched examples"),
         (audit["input_pairs"], audit["eligible_pairs_before_matching"], audit["available_pairs"], audit["matched_pairs"]),
         "Spelling pairs")
    lookup = {(row["alpha"], row["lambda"]): row for row in grid}
    for top, number in ((1, 4), (3, 5)):
        fig, ax = figure(f"Top-{top} accuracy across the tuning grid")
        matrix = [[100 * lookup[alpha, weight][f"top{top}_accuracy"] for weight in WEIGHTS] for alpha in ALPHAS]
        chart = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for y, values in enumerate(matrix):
            for x, value in enumerate(values):
                ax.text(x, y, f"{value:.2f}%", color="white" if value >= 60 else "#102a43", ha="center", va="center")
        ax.set(xticks=range(len(WEIGHTS)), xticklabels=WEIGHTS, yticks=range(len(ALPHAS)), yticklabels=ALPHAS,
               xlabel="Context weight λ", ylabel="Smoothing α")
        fig.colorbar(chart, ax=ax, label="Accuracy (%)")
        save(fig, f"0{number}_top{top}_heatmap")
    fig, ax = figure("Context weight and accuracy")
    for alpha, color in zip(ALPHAS, (blue, rust, turquoise), strict=True):
        for top, style in ((1, "-"), (3, "--")):
            ax.plot(WEIGHTS, [lookup[alpha, weight][f"top{top}_accuracy"] for weight in WEIGHTS],
                    style, color=color, marker="o", markersize=3.5, label=f"α {alpha:g} · Top-{top}")
    ax.set(xlabel="Context weight λ", ylabel="Accuracy", xticks=WEIGHTS)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncols=2, frameon=False, fontsize=8)
    save(fig, "06_weight_vs_accuracy")
    fig, ax = figure("Frozen M1 and selected M2")
    for offset, (label, metrics, color) in zip((-.18, .18), (("M1", baseline, blue), ("M2", best, turquoise)), strict=True):
        rectangles = ax.bar([offset, 1 + offset], [metrics["top1_accuracy"], metrics["top3_accuracy"]],
                            width=.32, label=label, color=color)
        ax.bar_label(rectangles, labels=[f"{metrics[f'top{k}_accuracy']:.2%}" for k in (1, 3)], padding=3, fontsize=9)
    ax.set(xticks=[0, 1], xticklabels=["Top-1", "Top-3"], ylabel="Accuracy", ylim=(0, 1.17))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    save(fig, "07_paired_accuracy")
    bars("08_fixes_and_regressions", "Changes in Top-1 correctness", ("Fixes", "Regressions"),
         (best["fixes"], best["regressions"]), "Examples")
    uncovered = [row for row in m2_rows if not row["covered"]]
    bars("09_coverage_and_failures", "Candidate coverage and retrieval failures",
         ("Target retrieved", "OOV only", "Beyond radius only", "OOV and beyond radius", "Other unavailable"),
         (audit["coverage"], sum(row["oov"] and not row["beyond_distance_2"] for row in uncovered),
          sum(row["beyond_distance_2"] and not row["oov"] for row in uncovered),
          sum(row["oov"] and row["beyond_distance_2"] for row in uncovered),
          sum(not row["oov"] and not row["beyond_distance_2"] for row in uncovered)), "Examples")
    fig, ax = figure("Candidate score components")
    preferred_ids = [item["example_id"] for key in ("fix", "regression", "ambiguous")
                     for item in error_analysis[key]["examples"]]
    by_id = {row["example_id"]: row for row in m2_rows}
    ordered = [by_id[key] for key in preferred_ids] + m2_rows
    example = next((row for row in ordered if any(score["m2_log_score"] is not None for score in row["score_components"])), None)
    if example is None:
        ax.text(.5, .5, "No benchmark example has a finite candidate score", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        scores = [row for row in example["score_components"] if row["m2_log_score"] is not None]
        starts = [0.0] * len(scores)
        labels = [row["word"] for row in scores]
        weight = best["lambda"]
        for title, key, color, factor in (
            ("Unigram", "log_prior", blue, 1), ("Error channel", "log_error_likelihood", rust, 1),
            ("Weighted left", "left_log_probability", turquoise, weight),
            ("Weighted right", "right_log_probability", "#63477e", weight),
        ):
            values = [factor * row[key] for row in scores]
            ax.barh(labels, values, left=starts, label=title, color=color)
            starts = [left + value for left, value in zip(starts, values, strict=True)]
        ax.invert_yaxis()
        ax.set_xlabel(f"Log score · Example {example['example_id'][:12]} · Target {example['target']}")
        ax.legend(frameon=False, ncols=2, fontsize=8, loc="upper left", bbox_to_anchor=(0, -.18))
    save(fig, "10_candidate_score_breakdown")
    return names


def report_results(run, model, examples, audit, ranks, contexts, covered, diagnostics, grid, baseline, best,
                   m1_top, selected_top, selected):
    root = run.output
    index = ALPHAS.index(best["alpha"])
    m1_rows, m2_rows, errors = diagnose(examples, ranks, [row[index] for row in contexts], covered, diagnostics,
                                       m1_top, selected_top, best)
    charts = make_charts(root, model, audit, grid, baseline, best, m2_rows, errors, run.guard)
    examples_path = "report/error_analysis.json"
    best_config = {"schema_version": 1, "selection_split": "validation", "run_key": run.run_key, **best,
                   "rule": ["top1", "top3", "smaller_context_weight", "smaller_alpha"],
                   "bigram_sha256": run.stages["models/bigram_v1.json"],
                   "benchmark_sha256": run.stages["benchmark/contextual_validation.json"],
                   "m1_sha256": run.identity["m1_sha256"]}
    records = {"models/best_config.json": best_config, "benchmark/statistics.json": audit,
               "metrics/tuning_results.json": grid, "metrics/contextual_m1.json": baseline,
               "predictions/m1.json": m1_rows, "predictions/selected_m2.json": m2_rows,
               examples_path: errors, "report/acress_probes.json": probes(selected)}
    for path, value in records.items():
        write_json(root / path, value)
    _csv(root / "metrics/tuning_results.csv", grid)
    outcome = ("The selection rule chose λ = 0. Tested contextual weights did not improve the primary validation "
               "objective over frozen M1." if best["lambda"] == 0 else
               "The selected setting uses a positive context weight. The table reports its paired validation differences.")
    summary = f"""# SpellContext Phase 7

{BENCHMARK_LABEL}.

- Dataset `{run.identity['dataset_id']}` · {run.identity['data_class']}
- Selection uses validation only, seed 42 and 15 configurations.
- Selected α = {best['alpha']:g} and λ = {best['lambda']:g}.
- {outcome}

| Model | Top-1 | Top-3 | Candidate coverage |
| --- | ---: | ---: | ---: |
| Frozen M1 | {baseline['top1_correct']}/{baseline['examples']} ({baseline['top1_accuracy']:.2%}) | {baseline['top3_correct']}/{baseline['examples']} ({baseline['top3_accuracy']:.2%}) | {baseline['covered']}/{baseline['examples']} ({baseline['coverage']:.2%}) |
| Selected M2 | {best['top1_correct']}/{best['examples']} ({best['top1_accuracy']:.2%}) | {best['top3_correct']}/{best['examples']} ({best['top3_accuracy']:.2%}) | {best['covered']}/{best['examples']} ({best['coverage']:.2%}) |

Top-1 changed by {best['top1_delta_percentage_points']:+.2f} percentage points, with {best['fixes']} fixes and {best['regressions']} regressions.
The denominator includes every frozen benchmark example. Top-1 and Top-3 among covered cases appear in the metrics files.
The isolated Phase 5 validation record has a different input and denominator and is recorded separately in `models/m1_reference.json`.

The seed fixes the order of pair selection and position sampling. Joining by correct word favors targets that occur in the
held-out Norvig text and have an unused matching sentence. The procedure inserts one observed Birkbeck error at a known
position into normalized text. It measures correction under this constructed setting and does not measure detection or
performance on naturally occurring error sentences. Ambiguity categories may overlap with outcome categories.
The two predefined `acress` probes are reported separately from benchmark outcomes.

The final held-out evaluation is pending.
"""
    atomic_bytes(root / "report/summary.md", summary.encode("utf-8"))
    return charts | records.keys() | {"metrics/tuning_results.csv", "report/summary.md"}
