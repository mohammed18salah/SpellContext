"""Phase 5 CSV exports, measured figures, reports, and checked download archives."""

import csv
import json
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .data_sources import write_json
from .phase5_input import RESUME_FILES, RESUME_NAME, checked_zip_members, digest_file, sha256

FIGURES = (
    "word_frequency", "word_length", "edit_distance", "error_operations", "edit_budget", "character_confusion",
    "validation_top1", "validation_top3", "validation_coverage", "validation_latency", "validation_disagreement",
)
RESULT_FILES = frozenset((
    *RESUME_FILES, "metadata/run_identity.json", "metadata/environment.json", "metadata/dataset_verification.json",
    "metrics/training_eda.json", "metrics/validation_metrics.json", "metrics/validation_metrics.csv",
    "predictions/validation_predictions.csv", "predictions/validation_error_analysis.csv",
    "logs/preflight.json", "logs/validation_status.json", "logs/experiment_log.md", "report/scientific_summary.md",
    *(f"charts/{figure}.{extension}" for figure in FIGURES for extension in ("png", "svg")),
))
BLUE, TEAL, RUST = "#35628b", "#177a74", "#9d5032"


def _csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
                             if isinstance(value, (list, dict)) else value for key, value in row.items()})


def export_validation(run, *, errors=False):
    path = run.output
    if errors:
        fields = ["example_category", *run.rows[0]]
        _csv(path / "predictions/validation_error_analysis.csv", run.examples, fields)
        return
    _csv(path / "predictions/validation_predictions.csv", run.rows, list(run.rows[0]))
    write_json(path / "metrics/validation_metrics.json", run.metrics)
    rows = []
    for cohort in ("primary", "unseen_observed_in_train"):
        metrics = run.metrics[cohort]
        for model, observations in metrics["models"].items():
            rows.extend({"cohort": cohort, "model": model, "metric": name, "unit": "percent",
                         "value": rate["percent"], "count": rate["count"], "denominator": rate["denominator"]}
                        for name, rate in observations.items())
        rows.extend({"cohort": cohort, "model": "shared", "metric": name, "unit": "percent",
                     "value": rate["percent"], "count": rate["count"], "denominator": rate["denominator"]}
                    for name, rate in metrics["diagnostics"].items())
        rows.extend({"cohort": cohort, "model": "M1−M0", "metric": name, "unit": "percentage_points", "value": value}
                    for name, value in metrics["M1_minus_M0_percentage_points"].items())
        rows.extend({"cohort": cohort, "model": stream, "metric": name, "unit": "milliseconds",
                     "value": value, "denominator": timings["count"]}
                    for stream, timings in metrics["latency_unique_observed"].items()
                    for name, value in timings.items() if name != "count")
        rows.append({"cohort": cohort, "model": "shared", "metric": "mean_candidate_count", "unit": "words",
                     "value": metrics["mean_candidate_count"], "denominator": metrics["pairs"]})
    _csv(path / "metrics/validation_metrics.csv", rows,
         ["cohort", "model", "metric", "unit", "value", "count", "denominator"])


def make_charts(run):
    import matplotlib
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    chart_dir = run.output / "charts"
    scope = "Synthetic fixture" if run.manifest["data_class"] == "synthetic" else "Birkbeck / Norvig development"
    made = []

    def axes(title, xlabel, ylabel, size=(6.8, 4.1)):
        figure, axis = plt.subplots(figsize=size, constrained_layout=True)
        figure.suptitle(f"{title}\n{scope}", weight="semibold")
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.24)
        axis.set_axisbelow(True)
        return figure, axis

    def save(name, figure):
        for extension in ("png", "svg"):
            figure.savefig(chart_dir / f"{name}.{extension}", dpi=300,
                           metadata={"Date": None} if extension == "svg" else None)
        plt.close(figure)
        made.append(name)

    def bars(name, title, xlabel, ylabel, values, *, note=None):
        figure, axis = axes(title, xlabel, ylabel)
        patches = axis.bar(list(values), list(values.values()), color=BLUE)
        for tick in axis.get_xticklabels():
            if len(tick.get_text()) > 8:
                tick.set_rotation(15)
                tick.set_ha("right")
        if note:
            axis.set_title(note, fontsize=9)
        if name == "edit_budget":
            axis.set_ylim(0, 1.12)
            axis.bar_label(patches, fmt="%.3f", padding=3)
        else:
            axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        save(name, figure)

    figure, axis = axes("Training word frequency distribution", "Occurrences per word type (log scale)",
                        "Word types at that frequency (log scale)")
    distribution = run.eda["word_frequency_distribution"]
    axis.scatter(list(distribution), list(distribution.values()), color=BLUE, s=14)
    axis.set(xscale="log", yscale="log")
    save("word_frequency", figure)
    bars("word_length", "Training word length distribution", "Token length (characters)", "Distinct word types",
         {str(k): v for k, v in run.eda["word_length_distribution_types"].items()})
    bars("edit_distance", "Training edit distance distribution", "Unrestricted Damerau–Levenshtein distance",
         "Training pairs", {str(k): v for k, v in run.eda["edit_distance_distribution"].items()},
         note="Distances above two are measured and excluded from channel fitting.")
    values = run.statistics["error_channel"]
    bars("error_operations", "Training edit operation counts", "Minimum-script operation", "Training events",
         {name: values["operation_counts"][name] for name in ("insertion", "deletion", "substitution", "transposition")})
    bars("edit_budget", "Learned training edit-budget probabilities", "Number of edit steps", "Probability",
         values["learned_probabilities"]["edit_budget"])
    confusions = values["substitution_counts"]
    symbols = run.channel.config.alphabet
    figure, axis = axes("Training substitution confusion matrix", "Observed character", "Intended character", (7, 6))
    im = axis.imshow([[confusions[source].get(target, 0) for target in symbols] for source in symbols],
                     cmap="Blues", interpolation="nearest")
    axis.set_xticks(range(len(symbols)), list(symbols), fontsize=8)
    axis.set_yticks(range(len(symbols)), list(symbols), fontsize=8)
    axis.grid(False)
    figure.colorbar(im, ax=axis, label="Aligned substitution events")
    save("character_confusion", figure)

    if run.complete:
        primary = run.metrics["primary"]
        for key in ("top1", "top3"):
            figure, axis = axes(f"Validation {key.replace('top', 'Top-')} accuracy", "Model", "Accuracy (%)")
            rates = [primary["models"][model][key] for model in ("M0", "M1")]
            rectangles = axis.bar(["M0", "M1"], [rate["percent"] for rate in rates], color=[BLUE, TEAL], width=.52)
            axis.bar_label(rectangles, labels=[f"{r['percent']:.2f}% ({r['count']:,}/{r['denominator']:,})" for r in rates],
                           padding=4)
            axis.set_ylim(0, 110)
            save(f"validation_{key}", figure)

        counts = Counter(row["failure_category"] for row in run.rows if not row["M1_top1_correct"])
        coverage = primary["diagnostics"]["candidate_coverage"]
        figure, axes_ = plt.subplots(1, 2, figsize=(10.6, 4.5), constrained_layout=True)
        figure.suptitle(f"Validation candidate coverage and M1 failures\n{scope}", weight="semibold")
        axes_[0].bar(["Covered", "Missing"], [coverage["count"], coverage["denominator"] - coverage["count"]],
                     color=[TEAL, RUST])
        axes_[0].set(xlabel="Gold in retrieval set", ylabel="Validation pairs")
        if counts:
            axes_[1].barh(list(counts), list(counts.values()), color=RUST)
            axes_[1].invert_yaxis()
        else:
            axes_[1].text(.5, .5, "No M1 Top-1 failures", ha="center", transform=axes_[1].transAxes)
            axes_[1].set_yticks([])
        axes_[1].set(xlabel="Validation pairs", ylabel="Exclusive M1 failure category")
        save("validation_coverage", figure)
        figure, axis = axes("Validation inference latency distribution", "Cold paired inference per unique form (ms)",
                            "Unique observed forms")
        latencies = [result["latency_ms"]["paired"] for result in run.cache.results.values()]
        axis.hist(latencies, bins=min(32, max(1, len(latencies))), color=TEAL)
        axis.set_title("One measured lookup per spelling, with both models sharing retrieval", fontsize=9)
        save("validation_latency", figure)

        figure, axis = axes("Validation Top-1 disagreement", "Validation pairs", "Correctness outcome")
        counts = primary["top1_agreement_counts"]
        labels = ["Both correct", "M1 only correct", "M0 only correct", "Both wrong"]
        bar = axis.barh(labels, [counts[k] for k in ("both_correct", "M1_only_correct", "M0_only_correct", "both_wrong")],
                        color=[TEAL, TEAL, BLUE, RUST])
        axis.invert_yaxis()
        axis.bar_label(bar, padding=4)
        axis.margins(x=.15)
        save("validation_disagreement", figure)
    return made


def _archive(root, destination, files, manifest_name, kind, run_key):
    checksums = {name: digest_file(root / name) for name in sorted(files)}
    manifest = {"schema_version": 1, "kind": kind, "run_key": run_key, "files": checksums}
    raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if manifest_name != "manifest.json":
        (root / manifest_name).write_bytes(raw)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / destination.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for name in sorted(files):
                archive.write(root / name, name)
            archive.writestr(manifest_name, raw)
        with ZipFile(staged) as archive:
            checked_zip_members(archive, files | {manifest_name})
            for name, checksum in checksums.items():
                if sha256(archive.read(name)).hexdigest() != checksum:
                    raise ValueError(f"download archive checksum mismatch: {name}")
            if archive.read(manifest_name) != raw:
                raise ValueError("download archive manifest mismatch")
        staged.replace(destination)
    return {"path": str(destination), "bytes": destination.stat().st_size, "sha256": digest_file(destination)}


def save_resume(run):
    return _archive(run.output, run.work / RESUME_NAME, RESUME_FILES, "manifest.json",
                    "spellcontext.phase5.resume", run.run_key)


def save_results(run):
    data_class = "Synthetic fixture" if run.manifest["data_class"] == "synthetic" else "Kaggle development data"
    lines = ["# SpellContext Phase 5 scientific summary", "", f"Data: **{data_class}**. Partition: **Validation**.",
             "", f"Dataset ID: {run.manifest['dataset_id']}. Run fingerprint: {run.run_key}.",
             "", "The unigram and error channel were fitted from their separate training files. "
             "The known-error policy uses edit distances one and two. M0 and M1 score the same candidates. "
             "The model file was frozen before validation.", "", "## Training", "",
             f"Norvig tokens: {run.statistics['unigram']['token_count']:,}. "
             f"Vocabulary: {run.statistics['unigram']['vocabulary_size']:,}. "
             f"Birkbeck channel-fitting pairs: {run.statistics['error_channel']['used']:,}.", "",
             "Cold inference timings describe unique observations. Cached results preserve their original timing samples.", "",
             "## Validation", ""]
    if run.complete:
        primary = run.metrics["primary"]
        lines.extend([
            f"Complete denominator: **{primary['pairs']:,} pairs**.",
            "Unreachable targets and empty candidate sets are included as misses.", "",
            "| Model | Top-1 | Top-3 |", "| --- | ---: | ---: |",
        ])
        for model, accuracy in primary["models"].items():
            lines.append(f"| {model} | {accuracy['top1']['percent']:.2f}% | {accuracy['top3']['percent']:.2f}% |")
        lines.extend(["", f"Candidate coverage: {primary['diagnostics']['candidate_coverage']['percent']:.2f}%.",
                      "", "### Error analysis", "",
                      "The saved categories describe observed outcomes. They do not establish why a model failed.", ""])
        lines.extend(f"- {name}: {count:,}" for name, count in run.example_counts.items())
        lines.extend(["", "Example failures shown when present:", ""])
        failures = {row["pair_id"]: row for row in run.examples if not row["M1_top1_correct"]}
        for row in list(failures.values())[:3]:
            winner = row["M1_top3"][0] if row["M1_top3"] else "(no candidate)"
            lines.append(f"- {row['pair_id']}: {row['observed']} → {row['target']}. "
                         f"M1 first prediction was {winner}. Category: {row['failure_category']}.")
        if not failures:
            lines.append("No M1 Top-1 failure was available in this run.")
    else:
        status = run.validation_status
        lines.extend([
            f"**Pending full validation.** {status['reason'] or 'Validation was incomplete'}. "
            f"Checkpoint covers {status['covered_checkpoint_pairs']:,} of {status['expected_pairs']:,} pairs.",
            "", "No full accuracy, coverage, or prediction export is available. Use the resume ZIP to continue.",
        ])
    (run.output / "report/scientific_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run.output / "logs/experiment_log.md").write_text(
        "# Phase 5 baseline experiment\n\n"
        f"- Data class: {data_class}\n- Objective: compare M0 and M1 on Birkbeck validation.\n"
        f"- Run fingerprint: {run.run_key}\n- Seed: 42\n"
        f"- Full validation status: {run.validation_status['status']}\n"
        "- See environment, validation status, preflight, model checksums, and scientific summary in this archive.\n",
        encoding="utf-8",
    )
    files = {name for name in RESULT_FILES if (run.output / name).is_file()}
    if not run.complete:
        files -= {
            "metrics/validation_metrics.json", "metrics/validation_metrics.csv",
            "predictions/validation_predictions.csv", "predictions/validation_error_analysis.csv",
            *(name for name in files if name.startswith("charts/validation_")),
        }
    return _archive(run.output, run.work / "SpellContext_Phase5_Results.zip", files,
                    "metadata/artifact_manifest.json", f"spellcontext.phase5.{run.validation_status['status']}",
                    run.run_key)
