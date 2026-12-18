"""Generate scoped scientific reports and paired evaluation figures."""

from collections import Counter
import csv
from io import StringIO
from math import isfinite
import re

from .contextual_benchmark import BENCHMARK_LABEL
from .phase7_tuning import atomic_bytes, pack_rank, read_json, write_json
from .phase8_metrics import error_analysis, failure_kind, paired_metrics


def _csv(path, cohorts):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("cohort", "model", "metric", "count", "denominator", "percent", "value", "unit"))
    for cohort, result in cohorts.items():
        for model, metrics in result["models"].items():
            for key, value in metrics.items():
                writer.writerow((cohort, model, key, value["count"], value["denominator"], value["percent"], "", ""))
        for key, value in result["diagnostics"].items():
            if "denominator" in value:
                writer.writerow((cohort, "shared", key, value["count"], value["denominator"], value["percent"], "", ""))
        for key, value in result["diagnostics"]["candidate_count"].items():
            writer.writerow((cohort, "shared", f"candidate_count_{key}", "", "", "", value, "count"))
        for key, value in result["paired_top1"].items():
            writer.writerow((cohort, "paired", f"top1_{key}", value, result["pairs"], "", "", ""))
        for metric, change in result["change"].items():
            for key, unit in (("net_correct", "count"), ("percentage_points", "percentage points"),
                              ("relative_error_reduction_percent", "percent")):
                writer.writerow((cohort, "paired", f"{metric}_{key}", "", "", "", change[key], unit))
        writer.writerow((cohort, "paired", "exact_mcnemar_top1_p", "", "", "", result["statistics"]["p_value_scientific"], "probability"))
    atomic_bytes(path, buffer.getvalue().encode("utf-8"))


def _plot(output, isolated, contextual, metrics_a, metrics_b, validation, examples, guard):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    blue, green, brown = "#204c74", "#147574", "#a24932"
    paths = set()

    def figure(title, size=(7.2, 4.2)):
        guard()
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        ax.set_title(title, loc="left", pad=12)
        ax.set_axisbelow(True)
        return fig, ax

    def save(fig, stem):
        for extension in ("png", "svg"):
            name = f"charts/{stem}.{extension}"
            fig.savefig(output / name, dpi=300, facecolor="white")
            paths.add(name)
        plt.close(fig)

    def pair_plot(stem, label, names, metrics):
        fig, ax = figure(f"{label} · Final Test (n = {metrics['pairs']:,})")
        for model, offset, color in zip(names, (-.17, .17), (blue, green), strict=True):
            values = [metrics["models"][model][f"top{k}"]["percent"] for k in (1, 3)]
            bars = ax.bar([offset, 1+offset], values, width=.30, label=model, color=color)
            ax.bar_label(bars, fmt="%.2f%%", padding=3)
        ax.set(xticks=(0, 1), xticklabels=("Top-1", "Top-3"), ylabel="Accuracy", ylim=(0, 115))
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.legend(frameon=False)
        save(fig, stem)

    def horizontal(stem, title, items, xlabel="Examples"):
        fig, ax = figure(title)
        bars = ax.barh(list(items), list(items.values()), color=blue)
        ax.bar_label(bars, fmt="%d", padding=4)
        ax.invert_yaxis()
        ax.margins(x=.20)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=.2)
        save(fig, stem)

    pair_plot("01_isolated_accuracy", "Isolated Birkbeck", ("M0", "M1"), metrics_a)
    pair_plot("02_contextual_accuracy", "Synthetic contextual benchmark", ("M1", "M2"), metrics_b)
    fig, ax = figure("Shared candidate coverage · Final Test")
    labels = [f"Isolated (n = {len(isolated):,})", f"Contextual (n = {len(contextual):,})"]
    hits = [metrics["diagnostics"]["coverage"]["percent"] for metrics in (metrics_a, metrics_b)]
    ax.barh(labels, hits, label="Target retrieved", color=green)
    ax.barh(labels, [100-x for x in hits], left=hits, label="Target absent", color=brown)
    ax.set(xlim=(0, 100), xlabel="Share of benchmark")
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncols=2)
    save(fig, "03_candidate_coverage")
    distances = Counter(row["edit_distance"] for row in isolated)
    fig, ax = figure("Edit distance to gold · Isolated Final Test")
    ax.bar(sorted(distances), [distances[d] for d in sorted(distances)], color=blue)
    ax.axvline(2.5, color=brown, linestyle="--", label="Radius-two cutoff")
    ax.set(xlabel="Unrestricted Damerau–Levenshtein distance", ylabel="Pairs")
    ax.legend(frameon=False)
    save(fig, "04_edit_distance")
    fig, ax = figure("Vocabulary and distance limits · Final Test")
    keys = ("out_of_vocabulary", "beyond_distance_2", "beyond_and_oov")
    for offset, color, data, label in ((-.17, blue, metrics_a, "Isolated"), (.17, green, metrics_b, "Contextual")):
        values = [data["diagnostics"][key]["percent"] for key in keys]
        bars = ax.bar([n+offset for n in range(3)], values, width=.29, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
    ax.set(xticks=range(3), xticklabels=("OOV", "Beyond radius", "Both"), ylabel="Share of benchmark", ylim=(0, 115))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(frameon=False)
    save(fig, "05_oov_analysis")
    agreement = metrics_b["paired_top1"]
    horizontal("06_contextual_fixes_regressions", "Changes in Top-1 correctness · Contextual Final Test",
               {"Fixes": agreement["fixes"], "Regressions": agreement["regressions"]})

    guard()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    fig.suptitle("Validation and Final Test within each experiment", fontweight="bold")
    for axis, cohort, names, final, label in zip(axes, ("isolated", "contextual"), (("M0", "M1"), ("M1", "M2")),
                                                 (metrics_a, metrics_b), ("Isolated Birkbeck", "Synthetic contextual"), strict=True):
        reference = validation[cohort]
        n = reference["pairs"] if cohort == "isolated" else reference["examples"]
        values = [(model, k) for model in names for k in (1, 3)]
        for offset, color, source in ((-.17, blue, "Validation"), (.17, green, "Final Test")):
            heights = [100*reference[f"{model}_top{k}"]/n if source == "Validation" else final["models"][model][f"top{k}"]["percent"]
                       for model, k in values]
            axis.bar([i+offset for i in range(len(values))], heights, width=.30, color=color, label=source)
        axis.set_title(f"{label}\nValidation n={n:,} · Final Test n={final['pairs']:,}")
        axis.set(xticks=range(len(values)), xticklabels=[f"{model}\nTop-{k}" for model,k in values], ylim=(0, 110))
        axis.yaxis.set_major_formatter(PercentFormatter(100))
    axes[0].set_ylabel("Accuracy")
    axes[1].legend(frameon=False)
    save(fig, "07_validation_vs_test")

    fig, ax = figure("Candidate score components · Contextual Final Test")
    sample = next((row for row in examples if any(score["m2_log_score"] is not None for score in row["scores"])), None)
    if sample is None:
        ax.text(.5, .5, "No finite candidate scores were observed", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        scores = [row for row in sample["scores"] if row["m2_log_score"] is not None]
        words = [row["word"] for row in scores]
        offsets = [0.0]*len(scores)
        for key, label, color in (("log_prior", "Unigram", blue), ("log_error_likelihood", "Channel", brown),
                                  ("weighted_context", "Weighted context", green)):
            values = [row[key] for row in scores]
            ax.barh(words, values, left=offsets, color=color, label=label)
            offsets = [left+value for left,value in zip(offsets,values,strict=True)]
        ax.set_xlabel(f"Log score · {sample['observed']} → {sample['target']} · pair {sample['pair_id']}")
        ax.invert_yaxis()
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18), ncols=3, fontsize=8)
    save(fig, "08_contextual_score_breakdown")

    guard()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5), sharey=True, layout="constrained")
    fig.suptitle("Mutually exclusive outcome categories · Final Test", fontweight="bold")
    categories = ("Top-1 correct", "Correct in positions 2–3", "Retrieved outside Top-3", "Eligible retrieval miss",
                  "OOV only", "Beyond two edits only", "OOV and beyond two edits")
    for axis, label, data, model in zip(axes, ("Isolated · M1", "Contextual · M2"), (isolated, contextual), ("M1", "M2"), strict=True):
        counts = Counter(failure_kind(row, model) for row in data)
        bars = axis.barh(categories, [counts[key] for key in categories], color=blue)
        axis.bar_label(bars, fmt="%d", padding=3, fontsize=8)
        axis.set(title=f"{label} (n = {len(data):,})", xlabel="Examples")
        axis.margins(x=.21)
    axes[0].invert_yaxis()
    save(fig, "09_failure_categories")
    fig, ax = figure("Inference latency · Final Test")
    unique = {row["observed"]: row["cold_ms"] for row in isolated}
    for field, values, color in (("Isolated M0 cold", [row["M0"] for row in unique.values()], blue),
                                 ("Isolated M1 cold", [row["M1"] for row in unique.values()], brown),
                                 ("Contextual M2 rerank only", [row["m2_rerank_ms"] for row in contextual], green)):
        values = sorted(max(value, 1e-6) for value in values)
        ax.step(values, [(i+1)/len(values) for i in range(len(values))], where="post", label=field, color=color)
    ax.set(xscale="log", xlabel="Latency in milliseconds (log scale)", ylabel="Cumulative share")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    save(fig, "10_latency_distribution")
    return paths


def _probes(corrector):
    rows = []
    for sentence in ("I walked acress the street.", "The farm has ten acress of land."):
        tokens = re.findall(r"[a-z]+", sentence.lower())
        m1, m2 = corrector.compare_sentence(tokens, tokens.index("acress"))
        rows.append({"sentence": sentence, "M1_top3": [row.word for row in m1 if isfinite(row.log_score)][:3],
                     "M2_top3": [{**pack_rank([row.baseline])[0], "m2_log_score": row.log_score,
                                  "left_log_probability": row.left_log_probability, "right_log_probability": row.right_log_probability}
                                 for row in m2 if isfinite(row.log_score)][:3]})
    return {"label": "Illustrative probes outside the measured final benchmarks", "examples": rows}


def _summary(identity, a, b, secondary, benchmark, failures):
    lines = ["# SpellContext final held-out evaluation", "", f"Dataset `{identity['dataset_id']}` · {identity['data_class']}.", "",
             f"{BENCHMARK_LABEL}.", "", "| Experiment | Model | Top-1 | Top-3 |", "| --- | --- | ---: | ---: |"]
    for label, cohort in (("Isolated test", a), ("Contextual test", b)):
        for model, metrics in cohort["models"].items():
            text = [f"{metrics[k]['count']:,}/{metrics[k]['denominator']:,} ({metrics[k]['percent']:.2f}%)" for k in ("top1", "top3")]
            lines.append(f"| {label} | {model} | {text[0]} | {text[1]} |")
    for label, cohort in (("Isolated", a), ("Contextual", b)):
        c, stats = cohort["paired_top1"], cohort["statistics"]
        lines += ["", f"{label} Top-1 changed by {cohort['change']['top1']['percentage_points']:+.2f} percentage points, with "
                  f"{c['fixes']:,} fixes and {c['regressions']:,} regressions. The nominal two-sided exact McNemar p-value is "
                  f"{stats['p_value_scientific']}. Candidate coverage was {cohort['diagnostics']['coverage']['percent']:.2f}%."]
    audit = benchmark["construction"]
    lines += ["", f"The contextual join matched {audit['matched_pairs']:,} of {audit['input_pairs']:,} held-out Birkbeck pairs. "
              "A known position and injected spelling characterize this benchmark. Matching favors targets found in unused Norvig sentences.",
              f"The isolated sensitivity analysis contains {secondary['pairs']:,} pairs whose observed form was absent from Birkbeck development.",
              "Exact p-values assume independent paired observations. Repeated targets and forms can introduce dependence. "
              "The statistics file reports the multiplicities and gives source sentence multiplicities for the contextual comparison.",
              "", "## Examples of final test failures", ""]
    for row in failures:
        lines.append(f"- {row['experiment']} pair `{row['pair_id']}`. {row['verified_facts']}")
    if len(failures) < 3:
        lines += ["", f"Only {len(failures)} distinct failures were available in the selected evidence categories."]
    lines += ["", "See `error_analysis.json` for source context, candidate scores, and hypotheses. The illustrative probes are in `acress_probes.json`.", ""]
    return "\n".join(lines)


def publish(run, isolated, contextual, benchmark, corrector):
    root = run.output
    a = paired_metrics(isolated,"M0","M1")
    subset = paired_metrics([row for row in isolated if row["unseen_observed_in_development"]],"M0","M1")
    b = paired_metrics(contextual,"M1","M2",contextual=True)
    errors_a = error_analysis(isolated,"M0","M1")
    errors_b = error_analysis(contextual,"M1","M2",contextual=True)
    failures = {}
    for label, errors, keys in (("Contextual", errors_b, ("regression", "unresolved_context", "both_wrong")),
                                ("Isolated", errors_a, ("beyond", "out_of_vocabulary", "ranked_poorly", "both_wrong"))):
        for category in keys:
            findings = errors[category]["examples"]
            for row in findings:
                if row["pair_id"] not in failures:
                    failures[row["pair_id"]] = {**row, "experiment": label}
                    break
    chosen = list(failures.values())[:6]
    validation = read_json(run.root / "metadata/validation_reference.json")
    ranked = [row for key in ("acress_type_fix", "fix", "regression") for row in errors_b[key]["examples"]] + contextual
    charts = _plot(root, isolated, contextual, a, b, validation, ranked, run.guard)
    values = {"metrics/isolated_test.json": {"split": "test", "primary": a, "development_unseen_observed": subset},
              "metrics/contextual_test.json": {"split": "test", "label": BENCHMARK_LABEL, "primary": b},
              "metrics/statistical_analysis.json": {"split": "test", **{
                  label: {"paired_top1": row["paired_top1"], "change": row["change"], **row["statistics"]}
                  for label,row in (("isolated", a), ("contextual", b), ("isolated_development_unseen_observed", subset))}},
              "predictions/isolated_test.json": isolated, "predictions/contextual_test.json": contextual,
              "benchmark/construction.json": benchmark["construction"],
              "report/error_analysis.json": {"isolated": errors_a, "contextual": errors_b, "featured_failures": chosen},
              "report/acress_probes.json": _probes(corrector), "metadata/validation_reference.json": validation}
    for name, value in values.items():
        write_json(root / name, value)
    _csv(root / "metrics/isolated_test.csv", {"primary": a, "development_unseen_observed": subset})
    _csv(root / "metrics/contextual_test.csv", {"primary": b})
    atomic_bytes(root / "report/summary.md", _summary(run.identity,a,b,subset,benchmark,chosen).encode("utf-8"))
    return charts | values.keys() | {"metrics/isolated_test.csv", "metrics/contextual_test.csv", "report/summary.md"}
