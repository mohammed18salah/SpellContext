"""Orchestrate the train-only Phase 5 fit and the resumable validation run."""

from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from math import fsum, isclose, isfinite
import os
from pathlib import Path
import platform
import random
import re
import sys
from time import perf_counter
from zipfile import ZipFile

from .candidate_generator import CandidateGenerator
from .data_sources import write_json
from .edit_distance import damerau_levenshtein_distance
from .error_model import ErrorModel
from .model_artifact import load_model_artifact, save_model_artifact
from .noisy_channel import NoisyChannelCorrector
from .phase5_input import RESUME_FILES, checked_zip_members, digest_file
from .phase5_reporting import export_validation, make_charts, save_resume, save_results
from .phase5_validation import Checkpoint, Pair, PairedPredictor, error_examples, metrics_for, prediction_rows, timing_report
from .training import TrainingConfig, TRAIN_FILES
from .unigram_model import UnigramLanguageModel

OUTPUT = "SpellContext_Phase5"
DIRECTORIES = ("models", "metrics", "predictions", "charts", "logs", "metadata", "report")
PAIR_COLUMNS = ["pair_id", "correct_normalized", "misspelling_normalized"]
SENTENCE_COLUMNS = ["sentence_id", "text_line", "start_char", "end_char", "tokens", "normalized_sha256"]
TOKEN = re.compile(r"[a-z]+")
SENTENCE = re.compile(r"[a-z]+(?: [a-z]+)*")


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _memory():
    """Return optional Linux RSS and effective RAM ceiling if readable."""
    result = {"rss_bytes": None, "ram_limit_bytes": None}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                result["rss_bytes"] = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    limits = []
    try:
        limits.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        pass
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = int(Path(name).read_text().strip())
            if value > 0:
                limits.append(value)
        except (OSError, ValueError):
            pass
    if limits:
        result["ram_limit_bytes"] = min(value for value in limits if value > 0) if any(v > 0 for v in limits) else None
    return result


def _csv(path, expected):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != expected:
            raise ValueError(f"unexpected schema in {path.name}")
        for row in reader:
            if None in row or any(value is None or value == "" for value in row.values()):
                raise ValueError(f"missing or extra field in {path.name}")
            yield row


def _split(root, split):
    directory = root / split
    sentences = (directory / "big.txt").read_text(encoding="utf-8").splitlines()
    manifest = list(_csv(directory / "big_sentences.csv", SENTENCE_COLUMNS))
    tokens = 0
    if not sentences or len(sentences) != len(manifest):
        raise ValueError(f"{split} sentence metadata count mismatch")
    for number, (sentence, row) in enumerate(zip(sentences, manifest, strict=True), 1):
        if not SENTENCE.fullmatch(sentence):
            raise ValueError(f"non-normalized {split} sentence {number}")
        count = sentence.count(" ") + 1
        if (int(row["text_line"]) != number or int(row["tokens"]) != count
                or not 0 <= int(row["start_char"]) < int(row["end_char"])
                or sha256(sentence.encode()).hexdigest() != row["normalized_sha256"]):
            raise ValueError(f"{split} sentence row {number} failed its manifest")
        tokens += count
    if len(set(sentences)) != len(sentences) or len({r["sentence_id"] for r in manifest}) != len(manifest):
        raise ValueError(f"duplicate sentences or IDs in {split}")
    pairs = []
    for row in _csv(directory / "birkbeck.csv", PAIR_COLUMNS):
        intended, observed = row["correct_normalized"], row["misspelling_normalized"]
        if intended == observed or not TOKEN.fullmatch(intended) or not TOKEN.fullmatch(observed):
            raise ValueError(f"invalid spelling pair in {split}: {row['pair_id']}")
        pairs.append(Pair(row["pair_id"], observed, intended))
    if (not pairs or len({pair.pair_id for pair in pairs}) != len(pairs)
            or len({(pair.observed, pair.target) for pair in pairs}) != len(pairs)):
        raise ValueError(f"empty or duplicated spelling pairs in {split}")
    return sentences, pairs, {"sentences": len(sentences), "tokens": tokens, "pairs": len(pairs)}


class Phase5Run:
    """One verified train/validation run. Cells call its stages in order."""

    def __init__(self, root, manifest, manifest_sha, work, notebook_sha, resume=None, *, synthetic=False):
        self.root, self.manifest, self.work = root, manifest, work.resolve()
        if manifest["data_class"] != ("synthetic" if synthetic else "frozen"):
            raise ValueError("real and synthetic runs require different packages")
        if not synthetic and (
            sys.platform != "linux" or self.work != Path("/kaggle/working")
            or not Path("/kaggle/input").is_dir()
            or not (root.resolve().is_relative_to(Path("/kaggle/input")) or root.resolve().is_relative_to(self.work))
        ):
            raise RuntimeError("real Phase 5 execution requires the Kaggle input and working directories")
        self.output = self.work / OUTPUT
        runtime = json.loads((root / "shared/kaggle/configs/phase5.json").read_text(encoding="utf-8"))
        if (set(runtime) != {"schema_version", "seed", "preflight_queries", "validation_budget_seconds",
                             "progress_interval_queries", "snapshot_interval_queries"}
                or runtime["schema_version"] != 1 or runtime["seed"] != 42
                or any(type(runtime[key]) is not int or runtime[key] < 1
                       for key in ("preflight_queries", "progress_interval_queries", "snapshot_interval_queries"))
                or not isfinite(runtime["validation_budget_seconds"]) or runtime["validation_budget_seconds"] <= 0):
            raise ValueError("invalid Phase 5 runtime configuration")
        self.runtime = runtime
        self.config = TrainingConfig(**json.loads((root / "shared/kaggle/configs/phase4.json").read_text()))
        if (self.config.max_edit_distance != 2 or self.config.seed != 42
                or self.config.dataset_id != manifest["dataset_id"]
                or self.config.channel_config().identity_probability != 0):
            raise ValueError("Phase 5 uses the fixed known-error radius-two baseline, dataset and seed")
        sources = {name: record["sha256"] for name, record in manifest["files"].items()
                   if name.startswith("shared/src/") and name.endswith(".py")}
        source_sha = sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        self.provenance = {
            "data_class": manifest["data_class"], "dataset_id": manifest["dataset_id"], "seed": 42,
            "package_manifest_sha256": manifest_sha, "source_code_sha256": source_sha,
            "notebook_workflow_sha256": notebook_sha, "input_files": manifest["files"],
            "upstream_source_sha256": manifest["source_sha256"], "training_config": asdict(self.config),
            "runtime_config": runtime,
        }
        self.run_key = sha256(json.dumps(self.provenance, sort_keys=True).encode()).hexdigest()
        self.resumed = self._initialize(resume)
        self.statistics = {}
        self.unigram = self.channel = self.model_receipt = None
        self.complete = False
        self.metrics = None
        self.examples = []
        self.example_counts = {}
        if (self.output / "models/noisy_channel.json").exists():
            self._load_fitted()

    def _initialize(self, resume):
        identity_path = self.output / "metadata/run_identity.json"
        if self.output.exists() and any(self.output.iterdir()):
            if resume or not identity_path.exists() or json.loads(identity_path.read_text())["run_key"] != self.run_key:
                raise ValueError("existing working outputs do not match this run; resume in a fresh working directory")
            return True
        restored = {}
        if resume:
            with ZipFile(resume) as archive:
                entries = checked_zip_members(archive, RESUME_FILES | {"manifest.json"})
                if entries["manifest.json"].file_size > 100_000:
                    raise ValueError("resume manifest too large")
                manifest = json.loads(archive.read("manifest.json"))
                if (manifest.get("kind") != "spellcontext.phase5.resume" or manifest.get("schema_version") != 1
                        or manifest.get("run_key") != self.run_key or set(manifest.get("files", {})) != RESUME_FILES):
                    raise ValueError("resume ZIP belongs to an incompatible development package or workflow")
                for name, checksum in manifest["files"].items():
                    if entries[name].file_size > 200 * 1024**2:
                        raise ValueError("resume file exceeds supported size")
                    data = archive.read(name)
                    if sha256(data).hexdigest() != checksum:
                        raise ValueError(f"resume checksum mismatch: {name}")
                    restored[name] = data
        for directory in DIRECTORIES:
            (self.output / directory).mkdir(parents=True, exist_ok=True)
        for name, data in restored.items():
            (self.output / name).write_bytes(data)
        write_json(identity_path, {"run_key": self.run_key, **self.provenance})
        return bool(resume)

    def _load_fitted(self):
        receipt = json.loads((self.output / "metadata/model_checksums.json").read_text())
        path = self.output / "models/noisy_channel.json"
        if receipt["run_key"] != self.run_key or receipt["sha256"] != digest_file(path):
            raise ValueError("saved model checksum or run identity differs")
        self.unigram, self.channel, metadata = load_model_artifact(path)
        if metadata["run_key"] != self.run_key:
            raise ValueError("model provenance does not match this package")
        self.statistics = json.loads((self.output / "metadata/training_statistics.json").read_text())
        self.model_receipt = receipt

    def environment(self):
        current = {
            "execution_utc": _timestamp(), "python": platform.python_version(), "platform": platform.platform(),
            "python_implementation": platform.python_implementation(), "dependencies": {"matplotlib": version("matplotlib")},
            "logical_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "accelerator_required": "CPU", "seed": 42, "source_code_sha256": self.provenance["source_code_sha256"],
            "dataset_id": self.manifest["dataset_id"], **_memory(),
        }
        path = self.output / "metadata/environment.json"
        history = json.loads(path.read_text()) if path.exists() else []
        write_json(path, [*history, current])
        return current

    def verify_data(self):
        metadata = json.loads((self.root / "dataset_metadata.json").read_text())
        if (metadata["dataset_id"] != self.manifest["dataset_id"] or metadata["seed"] != 42
                or metadata["upstream_source_sha256"] != self.manifest["source_sha256"]):
            raise ValueError("dataset metadata identity mismatch")
        self.train_sentences, self.train_pairs, train = _split(self.root, "train")
        validation_sentences, self.validation_pairs, validation = _split(self.root, "validation")
        counts = {"train": train, "validation": validation}
        if counts != metadata["splits"]:
            raise ValueError(f"measured counts differ from the pinned dataset metadata: {counts}")
        if (set(self.train_sentences).intersection(validation_sentences)
                or {p.target for p in self.train_pairs}.intersection(p.target for p in self.validation_pairs)
                or {p.pair_id for p in self.train_pairs}.intersection(p.pair_id for p in self.validation_pairs)):
            raise ValueError("split overlap violates the pinned protocol")
        evidence = {"counts": counts, "verified_files": len(self.manifest["files"]),
                    "input_policy": "verified development files and optional verified Phase 5 resume only"}
        write_json(self.output / "metadata/dataset_verification.json", evidence)
        return evidence

    def explore_training(self):
        frequency = Counter(token for sentence in self.train_sentences for token in sentence.split())
        distances = Counter(damerau_levenshtein_distance(row.target, row.observed) for row in self.train_pairs)
        self.eda = {
            "total_tokens": sum(frequency.values()), "unique_words": len(frequency),
            "most_frequent": sorted(frequency.items(), key=lambda entry: (-entry[1], entry[0]))[:20],
            "word_frequency_distribution": dict(sorted(Counter(frequency.values()).items())),
            "word_length_distribution_types": dict(sorted(Counter(map(len, frequency)).items())),
            "observed_misspelling_length_distribution": dict(sorted(Counter(len(p.observed) for p in self.train_pairs).items())),
            "edit_distance_distribution": dict(sorted(distances.items())),
            "out_of_radius_training_pairs": sum(n for distance, n in distances.items() if distance > 2),
        }
        write_json(self.output / "metrics/training_eda.json", self.eda)
        return {name: value for name, value in self.eda.items() if name != "word_frequency_distribution"}

    def fit_unigram(self):
        if self.unigram is None:
            before, start = _memory(), perf_counter()
            self.unigram = UnigramLanguageModel.fit(
                (token for sentence in self.train_sentences for token in sentence.split()),
                alpha=self.config.unigram_alpha, unknown_policy=self.config.unknown_policy,
            )
            duration = perf_counter() - start
            mass = fsum(self.unigram.probability(word) for word in sorted(self.unigram.support))
            if not isclose(mass, 1, abs_tol=1e-12) or self.unigram.total_tokens != self.eda["total_tokens"]:
                raise ValueError("unigram count or total probability check failed")
            self.statistics["unigram"] = {
                "training_seconds": duration, "token_count": self.unigram.total_tokens,
                "vocabulary_size": self.unigram.vocabulary_size, "support_size": len(self.unigram.support),
                "alpha": self.config.unigram_alpha, "unknown_policy": self.config.unknown_policy,
                "probability_sum": mass, "memory_before": before, "memory_after": _memory(),
                "top_words": [{"word": word, "count": count, "probability": self.unigram.probability(word)}
                              for word, count in self.eda["most_frequent"]],
            }
        return self.statistics["unigram"]

    def fit_channel(self):
        if self.channel is None:
            start = perf_counter()
            self.channel = ErrorModel.fit(((row.target, row.observed) for row in self.train_pairs),
                                          self.config.channel_config())
            elapsed = perf_counter() - start
            learned = self.channel.learned_distributions()
            factors = [learned["edit_budget"], learned["operation_all_types_legal"], learned["insertion_character"],
                       *learned["substitution_character"].values()]
            stats = self.channel.training_stats
            expected = self.eda["edit_distance_distribution"]
            budgets = dict(self.channel.edit_budget_counts)
            if (not all(isclose(fsum(factor.values()), 1, abs_tol=1e-12) for factor in factors)
                    or stats.seen != len(self.train_pairs) or stats.used == 0
                    or stats.beyond_radius != self.eda["out_of_radius_training_pairs"]
                    or any(count != expected.get(int(k), 0) for k, count in budgets.items())):
                raise ValueError("error-channel count or conditional probability check failed")
            self.statistics["error_channel"] = {
                **asdict(stats), "input_pairs": stats.seen, "training_seconds": elapsed,
                "edit_budget_counts": budgets, "operation_counts": dict(self.channel.operation_counts),
                "insertion_character_counts": self.channel.to_dict()["insertions"],
                "substitution_counts": self.channel.substitution_counts, "learned_probabilities": learned,
                "config": asdict(self.channel.config), "all_conditionals_normalized": True,
            }
        values = self.statistics["error_channel"]
        return {name: value for name, value in values.items() if name not in {
            "substitution_counts", "insertion_character_counts", "learned_probabilities"
        }} | {key: values["learned_probabilities"][key] for key in ("edit_budget", "operation_all_types_legal")}

    def build_index(self):
        memory, start = _memory(), perf_counter()
        self.generator = CandidateGenerator(self.unigram.vocabulary, max_distance=2)
        self.statistics["candidate_index"] = {
            **self.generator.index_statistics(), "build_seconds": perf_counter() - start,
            "memory_before": memory, "memory_after": _memory(),
        }
        return self.statistics["candidate_index"]

    def freeze(self):
        model = self.output / "models/noisy_channel.json"
        if not self.model_receipt:
            metadata = {"run_key": self.run_key, "dataset_id": self.config.dataset_id, "seed": 42,
                        "source_code_sha256": self.provenance["source_code_sha256"],
                        "training_data_sha256": {name: self.manifest["files"][name]["sha256"] for name in TRAIN_FILES},
                        "configuration": asdict(self.config),
                        "training_environment": json.loads((self.output / "metadata/environment.json").read_text())[-1],
                        "fit_statistics": {key: self.statistics[key] for key in ("unigram", "error_channel")}}
            self.model_receipt = {"run_key": self.run_key, **save_model_artifact(model, self.unigram, self.channel, metadata)}
            write_json(self.output / "metadata/training_statistics.json", self.statistics)
            write_json(self.output / "metadata/model_checksums.json", self.model_receipt)
        else:
            write_json(self.output / "metadata/training_statistics.json", self.statistics)
        frozen_u, frozen_c, _ = load_model_artifact(model)
        if (frozen_u.to_dict() != self.unigram.to_dict() or frozen_c.to_dict() != self.channel.to_dict()
                or self.model_receipt["sha256"] != digest_file(model)):
            raise ValueError("model round trip failed")
        fingerprint = sha256((self.run_key + self.model_receipt["sha256"]).encode()).hexdigest()
        checkpoint_path = self.output / "predictions/validation_checkpoint.sqlite3"
        if (self.output / "metrics/validation_metrics.json").exists() and not checkpoint_path.exists():
            raise ValueError("previous validation results are missing their checkpoint; use a fresh output directory or restore it")
        self.cache = Checkpoint(checkpoint_path, fingerprint)
        corrector = NoisyChannelCorrector(self.generator, frozen_u, frozen_c, include_original=False)
        self.predictor = PairedPredictor(self.generator, corrector, self.validation_pairs)
        if not self.cache.results.keys() <= self.predictor.targets.keys():
            raise ValueError("checkpoint contains observations outside the current validation partition")
        save_resume(self)
        return self.model_receipt

    def _process(self, word):
        if word not in self.cache.results:
            self.cache.store(word, self.predictor.score(word))

    def preflight(self):
        self.deadline = perf_counter() + self.runtime["validation_budget_seconds"]
        targets = sorted(self.predictor.targets)
        sample = random.Random(42).sample(targets, min(len(targets), self.runtime["preflight_queries"]))
        reason = None
        before = _memory()
        try:
            for word in sample:
                if perf_counter() >= self.deadline:
                    reason = "budget reached during preflight"
                    break
                self._process(word)
        except KeyboardInterrupt:
            reason = "preflight interrupted"
        measured = [self.cache.results[word] for word in sample if word in self.cache.results]
        timings = timing_report(measured)
        average = timings["paired"]["mean_ms"]
        remaining = len(targets) - len(self.cache.results)
        estimate = average * len(targets) / 1000 if average is not None else None
        remaining_estimate = average * remaining / 1000 if average is not None else None
        exceeds_budget = remaining_estimate is not None and remaining_estimate > max(0, self.deadline - perf_counter())
        if not reason and exceeds_budget and not self.resumed:
            reason = "estimated remaining validation exceeds the per-run budget; Run All again to continue in batches"
        self.preflight_evidence = {
            "sample_requested": len(sample), "sample_measured": len(measured), "sample_observed": sample,
            "latency_unique_observed": timings, "estimated_full_seconds": estimate,
            "estimated_remaining_seconds": remaining_estimate, "budget_seconds": self.runtime["validation_budget_seconds"],
            "estimate_basis": "cold inference time; checkpoint, export, and plotting overhead excluded",
            "memory_before": before, "memory_after": _memory(), "deferred_reason": reason,
            "resumed_bounded_batch": bool(self.resumed and exceeds_budget),
        }
        write_json(self.output / "logs/preflight.json", self.preflight_evidence)
        save_resume(self)
        return self.preflight_evidence

    def validate_all(self):
        reason = self.preflight_evidence["deferred_reason"]
        start = perf_counter()
        targets = sorted(self.predictor.targets)
        processed = 0
        if not reason:
            try:
                for word in targets:
                    if word in self.cache.results:
                        continue
                    if perf_counter() >= self.deadline:
                        reason = "validation budget reached"
                        break
                    self._process(word)
                    processed += 1
                    if processed % self.runtime["progress_interval_queries"] == 0:
                        print(f"Validation observations: {len(self.cache.results)}/{len(targets)}", flush=True)
                    if processed % self.runtime["snapshot_interval_queries"] == 0:
                        save_resume(self)
            except KeyboardInterrupt:
                reason = "validation interrupted"
        self.complete = len(self.cache.results) == len(targets)
        self.validation_status = {
            "status": "complete" if self.complete else "incomplete", "reason": None if self.complete else reason,
            "expected_pairs": len(self.validation_pairs), "total_unique_observed": len(targets),
            "cached_unique_observed": len(self.cache.results),
            "covered_checkpoint_pairs": sum(row.observed in self.cache.results for row in self.validation_pairs),
            "full_stage_wall_seconds": perf_counter() - start,
        }
        write_json(self.output / "logs/validation_status.json", self.validation_status)
        save_resume(self)
        return self.validation_status

    def measure_validation(self):
        if not self.complete:
            return "Validation is incomplete. Primary metrics and full prediction CSV are unavailable."
        if digest_file(self.output / "models/noisy_channel.json") != self.model_receipt["sha256"]:
            raise ValueError("frozen model file changed during validation")
        train_observed = {row.observed for row in self.train_pairs}
        self.rows = prediction_rows(self.validation_pairs, self.cache.results, self.unigram.vocabulary, train_observed)
        if len(self.rows) != len(self.validation_pairs):
            raise ValueError("incomplete validation prediction export")
        unseen = [row for row in self.rows if row["unseen_observed_in_train"]]
        self.metrics = {"partition": "validation", "data_class": self.manifest["data_class"],
                        "primary": metrics_for(self.rows, self.cache.results),
                        "unseen_observed_in_train": metrics_for(unseen, self.cache.results)}
        return self.metrics

    def export_predictions(self):
        if not self.complete:
            return "Validation is incomplete. Primary metrics and full prediction CSV are unavailable."
        export_validation(self)
        return {"exported_validation_pairs": len(self.rows)}

    def analyze_errors(self):
        if not self.complete:
            return "Error analysis awaits complete validation."
        self.examples, self.example_counts = error_examples(self.rows)
        export_validation(self, errors=True)
        return {"category_counts": self.example_counts, "exported_examples": len(self.examples),
                "examples": [{key: row[key] for key in ("example_category", "pair_id", "observed", "target",
                                                        "M0_top3", "M1_top3")} for row in self.examples]}

    def charts(self):
        return make_charts(self)

    def export(self):
        return save_results(self)
