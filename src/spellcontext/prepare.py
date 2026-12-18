"""Prepare traceable split artifacts from locally verified source corpora."""

import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .data_sources import SOURCES, sha256_file, verify_source, write_json
from .dataset_report import render_report, save_charts
from .datasets import (
    AUDIT_PAIR_FIELDS, EXPORT_PAIR_FIELDS, SEED, SPLIT_NAMES, SPLIT_PERCENTAGES,
    audit_birkbeck, parse_birkbeck, split_birkbeck, split_text,
)

DATASET_PROTOCOL = "spellcontext-phase2-v1"
STATS_FILE = Path("data/processed/dataset_stats.json")
SPLIT_DIR = Path("data/splits")
SENTENCE_FIELDS = ("sentence_id", "text_line", "start_char", "end_char", "tokens", "normalized_sha256")


def write_csv(path: Path, fieldnames: tuple, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_splits(work: Path, pair_subsets: dict, text_subsets: dict) -> None:
    for split in SPLIT_NAMES:
        directory = work / SPLIT_DIR / split
        directory.mkdir(parents=True)
        write_csv(directory / "birkbeck.csv", EXPORT_PAIR_FIELDS, pair_subsets[split])
        sentences = text_subsets[split]
        (directory / "big.txt").write_text(
            "".join(sentence.normalized + "\n" for sentence in sentences),
            encoding="utf-8", newline="\n",
        )
        write_csv(directory / "big_sentences.csv", SENTENCE_FIELDS, (
            {"sentence_id": sentence.sentence_id, "text_line": line, "start_char": sentence.start_char,
             "end_char": sentence.end_char, "tokens": sentence.tokens,
             "normalized_sha256": sha256(sentence.normalized.encode("utf-8")).hexdigest()}
            for line, sentence in enumerate(sentences, 1)
        ))


def prepare_data(raw_dir: Path, output_root: Path, *, charts: bool = True) -> dict:
    (big_text, big_meta), (birkbeck_text, birkbeck_meta) = (
        verify_source(source, raw_dir) for source in SOURCES
    )
    birkbeck = parse_birkbeck(birkbeck_text)
    pairs, pair_stats = audit_birkbeck(birkbeck)
    pair_subsets, pair_partition_stats = split_birkbeck(pairs)
    text_subsets, text_stats = split_text(big_text)
    version_material = "|".join((DATASET_PROTOCOL, str(SEED), big_meta["sha256"], birkbeck_meta["sha256"]))
    dataset_id = f"{DATASET_PROTOCOL}-{sha256(version_material.encode('ascii')).hexdigest()[:12]}"
    stats = {
        "dataset_id": dataset_id, "protocol": DATASET_PROTOCOL, "seed": SEED,
        "target_split_percentages": SPLIT_PERCENTAGES,
        "sources": [big_meta, birkbeck_meta],
        "birkbeck": {**pair_stats, **pair_partition_stats},
        "big_txt": text_stats,
        "training_examples": [
            {key: row[key] for key in ("pair_id", "misspelling_original", "correct_original")}
            for row in pair_subsets["train"][:2]
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".spellcontext-prepare-", dir=output_root) as temporary:
        work = Path(temporary)
        write_csv(work / "data/processed/birkbeck_pairs.csv", AUDIT_PAIR_FIELDS, pairs)
        write_csv(work / "data/processed/birkbeck_parse_issues.csv", ("line", "issue", "value"), birkbeck.issues)
        _write_splits(work, pair_subsets, text_subsets)
        stats["data_artifacts_sha256"] = {
            path.relative_to(work).as_posix(): sha256_file(path)
            for path in sorted((work / "data").rglob("*")) if path.is_file()
        }
        for name, digest in stats["data_artifacts_sha256"].items():
            existing = output_root / name
            if Path(name).is_relative_to(SPLIT_DIR) and existing.exists() and sha256_file(existing) != digest:
                raise ValueError(f"existing split differs: {existing}. Use a new --output-root for a new version")
        report_path = work / "docs/DATASET_REPORT.md"
        report_path.parent.mkdir()
        report_path.write_text(render_report(stats), encoding="utf-8", newline="\n")
        if charts:
            save_charts(stats, work / "results/charts")
        write_json(work / STATS_FILE, stats)
        # Write the checksum manifest last so consumers can detect an interrupted publication.
        staged = sorted(path.relative_to(work) for path in work.rglob("*") if path.is_file())
        staged.remove(STATS_FILE)
        for name in [*staged, STATS_FILE]:
            destination = output_root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            (work / name).replace(destination)
    return stats
