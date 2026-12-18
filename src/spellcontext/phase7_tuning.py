"""Exact cached ranking, validation metrics, and verified artifact I/O."""

from dataclasses import asdict
from hashlib import sha256
import json
from math import inf, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .noisy_channel import RankedCandidate
from .phase5_input import checked_zip_members, digest_file

ALPHAS = (0.01, 0.1, 1.0)
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0)
PRIORITY = ("top1", "top3", "smaller_context_weight", "smaller_alpha")


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def atomic_bytes(path, body):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as handle:
        staged = Path(handle.name)
        try:
            handle.write(body)
            handle.close()
            staged.replace(path)
        finally:
            handle.close()
            staged.unlink(missing_ok=True)


def write_json(path, value):
    atomic_bytes(path, json_bytes(value))


def read_json(path):
    return json.loads(path.read_bytes())


def write_archive(destination, entries, *, before_publish=None):
    """Write portable relative paths, then verify every entry before publishing."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".zip", delete=False) as handle:
        staged = Path(handle.name)
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for name, body in sorted(entries.items()):
                info = ZipInfo(name)
                info.create_system = 0
                info.external_attr = 0x20
                archive.writestr(info, body, compress_type=ZIP_DEFLATED)
        with ZipFile(staged) as archive:
            checked_zip_members(archive, entries.keys())
            # Reading the entire entry checks its CRC in zipfile.
            for name, body in entries.items():
                if sha256(archive.read(name)).digest() != sha256(body).digest():
                    raise ValueError(f"archive SHA256 mismatch: {name}")
        if before_publish is not None:
            before_publish()
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def export_archive(root, destination, names, manifest_name, kind, run_key, *, additional=None, before_publish=None):
    entries = {name: (root / name).read_bytes() for name in sorted(names)}
    entries.update(additional or {})
    manifest = {"schema_version": 1, "kind": kind, "run_key": run_key,
                "files": {name: sha256(body).hexdigest() for name, body in entries.items()}}
    raw = json_bytes(manifest)
    write_archive(destination, {**entries, manifest_name: raw}, before_publish=before_publish)
    if manifest_name != "manifest.json":
        atomic_bytes(root / manifest_name, raw)
    return {"path": str(destination), "bytes": destination.stat().st_size, "sha256": digest_file(destination)}


def pack_rank(records):
    """Use JSON null for a zero-probability log value (negative infinity)."""
    return [{key: None if value == -inf else value for key, value in asdict(row).items()} for row in records]


def unpack_rank(records):
    log_fields = {"log_prior", "log_error_likelihood", "log_score"}
    return [RankedCandidate(**{key: -inf if key in log_fields and value is None else value
                               for key, value in values.items()}) for values in records]


def context_terms(corrector, records, example):
    """Call the unchanged Phase 6 scorer once per candidate and smoothing setting."""
    rows = corrector.rerank(records, left=example["left"], right=example["right"])
    by_word = {row.word: (row.left_log_probability, row.right_log_probability) for row in rows}
    return [list(by_word[row.word]) for row in records]


def ranked_indices(m1, terms, weight):
    if weight == 0:
        return [(index, row.log_score) for index, row in enumerate(m1)]
    scores = [(index, row.log_score + weight * (left + right))
              for index, (row, (left, right)) in enumerate(zip(m1, terms, strict=True))]
    return sorted(scores, key=lambda item: (-item[1], m1[item[0]].edit_distance, m1[item[0]].word))


def top_words(m1, ranked):
    return [m1[index].word for index, score in ranked if isfinite(score)][:3]


def measures(examples, predictions, coverage, baseline):
    n = len(examples)
    if not n:
        raise ValueError("the frozen contextual benchmark has no examples")
    correct = [row["target"] in top[:1] for row, top in zip(examples, predictions, strict=True)]
    top3 = sum(row["target"] in top for row, top in zip(examples, predictions, strict=True))
    was_correct = [row["target"] in top[:1] for row, top in zip(examples, baseline, strict=True)]
    m1_top3 = sum(row["target"] in top for row, top in zip(examples, baseline, strict=True))
    covered = sum(coverage)
    top1 = sum(correct)
    return {
        "examples": n, "top1_correct": top1, "top1_accuracy": top1 / n,
        "top3_correct": top3, "top3_accuracy": top3 / n, "covered": covered, "coverage": covered / n,
        "covered_top1_accuracy": top1 / covered if covered else None,
        "covered_top3_accuracy": top3 / covered if covered else None,
        "top1_delta_percentage_points": 100 * (top1 - sum(was_correct)) / n,
        "top3_delta_percentage_points": 100 * (top3 - m1_top3) / n,
        "fixes": sum(new and not old for new, old in zip(correct, was_correct, strict=True)),
        "regressions": sum(old and not new for new, old in zip(correct, was_correct, strict=True)),
    }


def select_best(grid):
    return min(grid, key=lambda row: (-row["top1_correct"], -row["top3_correct"], row["lambda"], row["alpha"]))


def rank_grid(examples, all_m1, all_context, coverage, guard):
    started = perf_counter()
    m1_top = [top_words(records, ranked_indices(records, None, 0)) for records in all_m1]
    baseline = measures(examples, m1_top, coverage, m1_top)
    baseline["seconds"] = perf_counter() - started
    grid, best_predictions = [], None
    best = None
    for alpha_index, alpha in enumerate(ALPHAS):
        for weight in WEIGHTS:
            guard()
            started = perf_counter()
            if weight == 0:
                predictions = m1_top
            else:
                predictions = [top_words(rows, ranked_indices(rows, terms[alpha_index], weight))
                               for rows, terms in zip(all_m1, all_context, strict=True)]
            metrics = measures(examples, predictions, coverage, m1_top)
            row = {"experiment_id": f"a{alpha:g}-l{weight:g}", "alpha": alpha, "lambda": weight,
                   "reused_m1_predictions": weight == 0, **metrics, "seconds": perf_counter() - started}
            if weight == 0 and metrics != {key: baseline[key] for key in metrics}:
                raise ValueError("zero-weight configuration differs from M1")
            grid.append(row)
            if best is None or select_best((best, row)) is row:
                best, best_predictions = row, predictions
            print(f"{row['experiment_id']}: {row['top1_correct']}/{len(examples)} Top-1, "
                  f"{row['top3_correct']}/{len(examples)} Top-3")
    guard()
    return grid, baseline, best, m1_top, best_predictions
