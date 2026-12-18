"""Resumable Kaggle orchestration for the frozen contextual validation experiment."""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import product
import json
from math import fsum, isclose
import os
from pathlib import Path
import platform
from time import perf_counter
from zipfile import ZipFile

from .bigram_model import END, START, UNKNOWN, BigramLanguageModel
from .candidate_generator import CandidateGenerator
from .contextual_benchmark import BENCHMARK_LABEL
from .contextual_corrector import ContextualCorrector
from .edit_distance import damerau_levenshtein_distance
from .model_artifact import load_model_artifact
from .noisy_channel import NoisyChannelCorrector
from .phase5_input import checked_zip_members, digest_file
from .phase5_validation import Checkpoint
from .phase6_inputs import DevelopmentInputs
from .phase7_tuning import (
    ALPHAS, PRIORITY, WEIGHTS, atomic_bytes, context_terms, export_archive, json_bytes, pack_rank,
    rank_grid, ranked_indices, read_json, unpack_rank, write_json,
)

OUTPUT_NAME = "SpellContext_Phase7"
RESUME_NAME = "SpellContext_Phase7_Resume.zip"
RESULTS_NAME = "SpellContext_Phase7_Results.zip"
BIGRAM = "models/bigram_v1.json"
BENCHMARK = "benchmark/contextual_validation.json"
BUILD_AUDIT = "benchmark/construction.json"
FIT_STATS = "metadata/bigram_training.json"
FIT_TIME = "logs/count_fit.json"
STATE = "metadata/frozen_stages.json"
CACHE = "predictions/checkpoint.sqlite3"
IDENTITY = "metadata/experiment.json"
PREFLIGHT = "logs/preflight.json"
STAGES = {BIGRAM, BENCHMARK, BUILD_AUDIT, FIT_STATS, FIT_TIME}
RESUMABLE = STAGES | {STATE, CACHE, IDENTITY, PREFLIGHT}


class BudgetExceeded(RuntimeError):
    """The configured wall-clock allowance was reached."""


def _linux_int(path):
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None


def memory():
    result = {"process_peak_rss_bytes": None, "cgroup_limit_bytes": _linux_int("/sys/fs/cgroup/memory.max"),
              "host_total_bytes": None}
    try:
        import resource

        result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        with Path("/proc/meminfo").open() as stream:
            result["host_total_bytes"] = next(int(line.split()[1]) * 1024 for line in stream
                                              if line.startswith("MemTotal:"))
    except (ImportError, OSError, StopIteration):
        pass
    if result["cgroup_limit_bytes"] is None:
        limit = _linux_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        if limit is not None and limit < 2**60:
            result["cgroup_limit_bytes"] = limit
    return result


def environment(requirements):
    dependencies = {}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name = line.split("==", 1)[0].split(">=", 1)[0].strip()
            try:
                dependencies[name] = version(name)
            except PackageNotFoundError:
                dependencies[name] = None
    cpu = platform.processor() or platform.machine()
    try:
        with Path("/proc/cpuinfo").open() as stream:
            cpu = next(line.partition(":")[2].strip() for line in stream if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu": cpu,
            "logical_cpus": os.cpu_count(), "memory": memory(), "dependencies": dependencies,
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"), "seed": 42}


def training_diagnostics(model, smoothing_models, duration):
    frequencies = [(left, right, count) for left, row in model.bigram_counts.items() for right, count in row.items()]
    ordered = sorted(frequencies, key=lambda item: (-item[2], item[0], item[1]))[:20]
    checks = {}
    examples = [(left, right) for left, right, _ in ordered[:4]]
    examples.append((UNKNOWN, END))
    for alpha, variant in smoothing_models.items():
        support = len(variant.support)
        max_error = 0.0
        for left, row in variant.bigram_counts.items():
            denominator = sum(row.values()) + alpha * support
            observed_mass = fsum(variant.probability(right, left) for right in row)
            unseen_mass = (support - len(row)) * alpha / denominator
            max_error = max(max_error, abs(1 - (observed_mass + unseen_mass)))
        # A known or unknown context absent from the counts has uniform outcomes.
        empty = sorted((variant.vocabulary | {UNKNOWN}) - variant.bigram_counts.keys())
        if empty:
            max_error = max(max_error, abs(1 - support * variant.probability(END, empty[0])))
        if not isclose(max_error, 0.0, abs_tol=1e-10):
            raise ValueError(f"normalization check failed for alpha {alpha}")
        checks[str(alpha)] = {"checked_observed_contexts": len(variant.bigram_counts),
                              "uniform_contexts": len(empty), "max_abs_error": max_error}
    return {
        "schema_version": 1, "count_fit_seconds": duration, "normalized_tokens": sum(model.unigram_counts.values()),
        "sentences": model.sentence_count, "vocabulary_size": len(model.vocabulary), "outcome_support": len(model.support),
        "bigram_occurrences": sum(count for _, _, count in frequencies), "unique_bigrams": len(frequencies),
        "sentence_boundaries": {START: model.sentence_count, END: model.sentence_count},
        "unknown_policy": "Training and inference tokens outside the frozen M1 vocabulary map to <unk>. "
                          "The candidate set stays within the frozen lexical vocabulary.",
        "training_unknown_tokens": model.unigram_counts.get(UNKNOWN, 0),
        "most_frequent_bigrams": [{"left": left, "right": right, "count": count} for left, right, count in ordered],
        "normalization": checks, "memory_after_diagnostics": memory(),
        "examples": [{"alpha": alpha, "left": left, "right": right,
                      "count": variant.bigram_counts.get(left, {}).get(right, 0),
                      "context_count": sum(variant.bigram_counts.get(left, {}).values()),
                      "probability": variant.probability(right, left)}
                     for alpha, variant in smoothing_models.items() for left, right in examples],
    }


class Phase7Run:
    def __init__(self, root, manifest, pin, input_root, work):
        self.started = perf_counter()
        self.work = work
        self.output = work / OUTPUT_NAME
        self.root = root
        self.manifest = manifest
        self.config = read_json(root / "phase7_config.json")
        self.inputs = DevelopmentInputs(root / "phase6", manifest["phase6_manifest_sha256"])
        if (self.config["schema_version"], self.config["seed"], self.config["fit_split"], self.config["selection_split"],
            tuple(self.config["alpha"]), tuple(self.config["context_weight"]), tuple(self.config["selection_priority"])) != (
            1, 42, "train", "validation", ALPHAS, WEIGHTS, PRIORITY,
        ) or self.inputs.tuning_grid() != tuple(product(ALPHAS, WEIGHTS)):
            raise ValueError("unexpected Phase 7 validation protocol")
        self.budget = self.config["runtime_budget_seconds"]
        if self.budget <= 0 or self.config["preflight_examples"] <= 0:
            raise ValueError("runtime budget and preflight size must be positive")
        models = {name: record["sha256"] for name, record in manifest["files"].items()
                  if name.startswith("phase6/shared/src/")}
        data = {name: record["sha256"] for name, record in manifest["files"].items()
                if name.startswith(("phase6/train/", "phase6/validation/"))}
        inner = read_json(root / "phase6/manifest.json")
        self.identity = {
            "schema_version": 1, "data_class": "synthetic fixture" if manifest["synthetic_fixture"] else "frozen development",
            "dataset_id": manifest["dataset_id"], "development_manifest_sha256": pin,
            "phase6_manifest_sha256": manifest["phase6_manifest_sha256"], "split_sha256": data,
            "corpus_source_sha256": inner.get("source_sha256", {}),
            "code_sha256": sha256(json_bytes(models)).hexdigest(), "source_file_sha256": models,
            "m1_sha256": manifest["baseline_model_sha256"], "configuration": self.config,
        }
        self.run_key = sha256(json_bytes(self.identity)).hexdigest()
        self.identity["run_key"] = self.run_key
        for folder in ("models", "benchmark", "metrics", "predictions", "charts", "logs", "metadata", "report"):
            (self.output / folder).mkdir(parents=True, exist_ok=True)
        if not (self.output / IDENTITY).exists():
            self.restore(input_root)
        if (self.output / IDENTITY).exists() and read_json(self.output / IDENTITY) != self.identity:
            raise ValueError("working directory belongs to an incompatible Phase 7 experiment")
        write_json(self.output / IDENTITY, self.identity)
        self.stages = read_json(self.output / STATE) if (self.output / STATE).exists() else {}
        if (not self.stages.keys() <= STAGES or any(digest_file(self.output / name) != checksum
                                                  for name, checksum in self.stages.items())):
            raise ValueError("frozen Phase 7 stage checksum mismatch")
        write_json(self.output / "metadata/environment.json", environment(root / "phase6/shared/requirements.txt"))
        print(f"Phase 7 {self.identity['data_class']}, dataset {manifest['dataset_id']}, run {self.run_key[:12]}")

    def restore(self, input_root):
        paths = sorted(input_root.rglob(RESUME_NAME))
        if not paths:
            return
        if len(paths) != 1:
            raise ValueError("attach at most one Phase 7 resume archive")
        with ZipFile(paths[0]) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            files = manifest["files"]
            if (manifest.get("kind") != "spellcontext.phase7.resume" or manifest.get("schema_version") != 1
                    or manifest.get("run_key") != self.run_key or IDENTITY not in files or not files.keys() <= RESUMABLE):
                raise ValueError("incompatible Phase 7 resume archive")
            checked_zip_members(archive, files.keys() | {"manifest.json"})
            verified = {name: archive.read(name) for name in files}
            if (any(sha256(body).hexdigest() != files[name] for name, body in verified.items())
                    or json.loads(verified[IDENTITY]) != self.identity):
                raise ValueError("Phase 7 resume archive checksum mismatch")
            for name, body in verified.items():
                atomic_bytes(self.output / name, body)
        print(f"Restored verified checkpoint from {paths[0].name}")

    def guard(self):
        if perf_counter() - self.started >= self.budget:
            raise BudgetExceeded(f"configured {self.budget:g}-second session budget reached")

    def freeze(self, **files):
        for name, content in files.items():
            write_json(self.output / name, content)
            self.stages[name] = digest_file(self.output / name)
        write_json(self.output / STATE, self.stages)

    def save_resume(self):
        files = {IDENTITY, *self.stages}
        files |= {name for name in (STATE, CACHE, PREFLIGHT) if (self.output / name).is_file()}
        return export_archive(self.output, self.work / RESUME_NAME, files, "manifest.json",
                              "spellcontext.phase7.resume", self.run_key)

    def completed_run(self):
        path = self.work / RESULTS_NAME
        if not path.is_file():
            return None
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("metadata/artifact_manifest.json"))
            if manifest.get("kind") != "spellcontext.phase7.complete" or manifest.get("run_key") != self.run_key:
                raise ValueError("existing results archive belongs to a different Phase 7 run")
            files = manifest["files"]
            checked_zip_members(archive, files.keys() | {"metadata/artifact_manifest.json"})
            if any(sha256(archive.read(name)).hexdigest() != value for name, value in files.items()):
                raise ValueError("existing results archive failed checksum verification")
            status = json.loads(archive.read("logs/status.json"))
        if (self.output / "report/summary.md").is_file() and self.stages.keys() == STAGES:
            result = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest_file(path)}
            return {**status, "results": result, "resume": self.save_resume()}
        raise ValueError("existing results archive has no corresponding local output directory")

    def open_baseline(self):
        artifact = self.inputs.baseline_artifact()
        verification = read_json(self.root / "phase5_verification.json")
        if (verification["model_sha256"] != digest_file(artifact)
                or verification["model_sha256"] != self.identity["m1_sha256"]
                or verification["partition"] != "validation"
                or verification["run_key"] != read_json(self.root / "phase6/manifest.json")["phase5_run_key"]):
            raise ValueError("Phase 5 isolated validation reference does not identify this M1")
        prior, channel, _ = load_model_artifact(artifact)
        receipt = {"sha256": self.identity["m1_sha256"], "phase5_run_key": verification["run_key"],
                   "isolated_validation_reference": verification["primary"], "data_class": self.identity["data_class"]}
        write_json(self.output / "models/m1_reference.json", receipt)
        return NoisyChannelCorrector(CandidateGenerator(prior.vocabulary, max_distance=2), prior, channel)

    def fit_bigram(self, vocabulary):
        if BIGRAM in self.stages:
            envelope = read_json(self.output / BIGRAM)
            if (envelope["kind"], envelope["schema_version"], envelope["run_key"]) != (
                "spellcontext.bigram", 1, self.run_key,
            ) or envelope["payload_sha256"] != sha256(json_bytes(envelope["payload"])).hexdigest():
                raise ValueError("incompatible bigram artifact")
            model = BigramLanguageModel.from_dict(envelope["payload"])
            duration = read_json(self.output / FIT_TIME)["seconds"]
        else:
            self.guard()
            started = perf_counter()
            with self.inputs.training_sentences() as sentences:
                model = BigramLanguageModel.fit(sentences, vocabulary, alpha=ALPHAS[0])
            duration = perf_counter() - started
            if (model.sentence_count, sum(model.unigram_counts.values())) != (
                self.config["expected_train_sentences"], self.config["expected_train_tokens"],
            ):
                raise ValueError("training sentence or token count differs from the frozen configuration")
            payload = model.to_dict()
            envelope = {"schema_version": 1, "kind": "spellcontext.bigram", "run_key": self.run_key,
                        "payload": payload, "payload_sha256": sha256(json_bytes(payload)).hexdigest()}
            self.freeze(**{BIGRAM: envelope, FIT_TIME: {"seconds": duration}})
        if model.vocabulary != vocabulary or model.alpha != ALPHAS[0]:
            raise ValueError("bigram artifact does not use the frozen M1 vocabulary and storage alpha")
        variants = {alpha: model if alpha == model.alpha else
                    BigramLanguageModel(vocabulary, model.bigram_counts, alpha=alpha) for alpha in ALPHAS}
        if FIT_STATS not in self.stages:
            self.guard()
            self.freeze(**{FIT_STATS: training_diagnostics(model, variants, duration)})
        print(f"Bigram count table frozen ({model.sentence_count:,} training sentences).")
        return model, variants

    def build_benchmark(self):
        if {BENCHMARK, BUILD_AUDIT} <= self.stages.keys():
            return read_json(self.output / BENCHMARK)["examples"], read_json(self.output / BUILD_AUDIT)
        self.guard()
        started = perf_counter()
        artifact = self.inputs.validation_benchmark()
        spellings = defaultdict(set)
        with (self.root / "phase6/validation/birkbeck.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                spellings[row["misspelling_normalized"]].add(row["correct_normalized"])
        examples = []
        for item in artifact.examples:
            ident = sha256(json_bytes([item.split, item.sentence_id, item.pair_id, item.position])).hexdigest()
            examples.append({"example_id": ident, "sentence_id": item.sentence_id, "pair_id": item.pair_id,
                             "original": " ".join(item.original), "corrupted": " ".join(item.corrupted),
                             "position": item.position, "target": item.target, "observed": item.observed,
                             "left": item.original[item.position - 1] if item.position else START,
                             "right": item.original[item.position + 1] if item.position + 1 < len(item.original) else END,
                             "validation_targets_for_observed": sorted(spellings[item.observed])})
        if not examples:
            raise ValueError("no benchmark example could be constructed")
        audit = {**artifact.audit, "label": BENCHMARK_LABEL, "seconds": perf_counter() - started,
                 "unique_observed": len({row["observed"] for row in examples}),
                 "matched_pairs": len(examples), "unmatched_pairs": artifact.audit["input_pairs"] - len(examples),
                 "duplicate_exclusions": {"sentences": artifact.audit["duplicate_sentences"],
                                          "pairs": artifact.audit["pair_exclusions"].get("duplicate_pair", 0),
                                          "contexts": artifact.audit["pair_exclusions"].get("duplicate_context", 0)}}
        self.freeze(**{BENCHMARK: {"schema_version": 1, "split": "validation", "label": BENCHMARK_LABEL,
                                  "source_text_format": "frozen normalized tokenized sentences", "examples": examples},
                       BUILD_AUDIT: audit})
        print(f"Contextual benchmark frozen ({len(examples):,} validation examples).")
        return examples, audit

    def cache_scores(self, baseline, variants, examples):
        fingerprint = sha256(json_bytes({"run_key": self.run_key, "benchmark_sha256": self.stages[BENCHMARK],
                                        "bigram_sha256": self.stages[BIGRAM]})).hexdigest()
        checkpoint = Checkpoint(self.output / CACHE, fingerprint)
        context_models = [ContextualCorrector(baseline, model, context_weight=1) for model in variants.values()]
        observations = tuple(sorted({row["observed"] for row in examples}))
        expected_keys = {f"m1:{word}" for word in observations} | {f"ctx:{row['example_id']}" for row in examples}
        if not checkpoint.results.keys() <= expected_keys:
            raise ValueError("unexpected contextual cache keys")

        def score(example):
            self.guard()
            m1_key = f"m1:{example['observed']}"
            if m1_key not in checkpoint.results:
                started = perf_counter()
                records = baseline.rank(example["observed"], mode="M1")
                checkpoint.store(m1_key, {"records": pack_rank(records), "seconds": perf_counter() - started})
            records = unpack_rank(checkpoint.results[m1_key]["records"])
            self.guard()
            context_key = f"ctx:{example['example_id']}"
            if context_key not in checkpoint.results:
                started = perf_counter()
                terms = [context_terms(corrector, records, example) for corrector in context_models]
                checkpoint.store(context_key, {"terms": terms, "seconds": perf_counter() - started})
            return records, checkpoint.results[context_key]["terms"]

        if not (self.output / PREFLIGHT).is_file():
            n = min(len(examples), self.config["preflight_examples"])
            sample = sorted(examples, key=lambda item: item["example_id"])[:n]
            started = perf_counter()
            checked_candidates = 0
            cache_elapsed = ranking_elapsed = 0.0
            for row in sample:
                start_cache = perf_counter()
                cached, terms = score(row)
                cache_elapsed += perf_counter() - start_cache
                direct = baseline.rank(row["observed"], mode="M1")
                if direct != cached:
                    raise ValueError("cached and direct M1 rankings or score components differ")
                checked_candidates += len(cached)
                for index, model in enumerate(variants.values()):
                    for weight in WEIGHTS:
                        corrector = ContextualCorrector(baseline, model, context_weight=weight)
                        direct_context = corrector.rerank(direct, left=row["left"], right=row["right"])
                        start_ranking = perf_counter()
                        cached_context = [(cached[i].word, value) for i, value in ranked_indices(cached, terms[index], weight)]
                        ranking_elapsed += perf_counter() - start_ranking
                        if [(item.word, item.log_score) for item in direct_context] != cached_context:
                            raise ValueError("cached contextual ranking differs from direct Phase 6 scoring")
            elapsed = perf_counter() - started
            inference = sum(checkpoint.results[f"m1:{word}"]["seconds"] for word in {row["observed"] for row in sample})
            contexts = sum(checkpoint.results[f"ctx:{row['example_id']}"]["seconds"] for row in sample)
            estimate = inference * len(observations) / len({row["observed"] for row in sample}) + contexts * len(examples) / n
            remaining_estimate = (estimate + (max(0.0, cache_elapsed - inference - contexts) + ranking_elapsed)
                                  * len(examples) / n - cache_elapsed)
            estimated_total = perf_counter() - self.started + max(remaining_estimate, 0.0)
            write_json(self.output / PREFLIGHT, {"fingerprint": fingerprint, "example_ids": [row["example_id"] for row in sample],
                                                "candidate_rows_checked": checked_candidates, "exact_direct_agreement": True,
                                                "checked_alpha_lambda_count": 15, "seconds": elapsed,
                                                "estimated_full_cache_compute_seconds": estimate,
                                                "estimated_total_seconds_before_reporting": estimated_total,
                                                "session_budget_seconds": self.budget,
                                                "estimate_excludes": "full metric aggregation, report figures and archive snapshots"})
            print(f"Preflight verified {n} examples. Estimated total through grid ranking {estimated_total:.1f}s; "
                  "metric aggregation, figures and archive snapshots add time.")
        elif read_json(self.output / PREFLIGHT)["fingerprint"] != fingerprint:
            raise ValueError("preflight receipt refers to a different experiment")
        for index, row in enumerate(examples, 1):
            score(row)
            if index % 100 == 0 or index == len(examples):
                print(f"Cached and verified {index:,}/{len(examples):,} examples")
            if index % 500 == 0:
                self.save_resume()
        if checkpoint.results.keys() != expected_keys:
            raise ValueError("contextual cache is incomplete")
        self.save_resume()
        write_json(self.output / "logs/cache_timing.json", {
            "checkpoint_fingerprint": fingerprint, "unique_m1_observations": len(observations), "contexts": len(examples),
            "m1_compute_seconds": sum(checkpoint.results[f"m1:{word}"]["seconds"] for word in observations),
            "context_compute_seconds": sum(checkpoint.results[f"ctx:{row['example_id']}"]["seconds"] for row in examples),
        })
        return ([unpack_rank(checkpoint.results[f"m1:{row['observed']}"]["records"]) for row in examples],
                [checkpoint.results[f"ctx:{row['example_id']}"]["terms"] for row in examples])

    def execute(self):
        from .phase7_reporting import report_results

        complete = self.completed_run()
        if complete is not None:
            return complete
        try:
            baseline = self.open_baseline()
            model, variants = self.fit_bigram(baseline.candidate_vocabulary)
            examples, audit = self.build_benchmark()
            self.save_resume()
            ranks, contexts = self.cache_scores(baseline, variants, examples)
            coverage = [any(item.word == row["target"] for item in candidates)
                        for row, candidates in zip(examples, ranks, strict=True)]
            diagnostics = [{"oov": row["target"] not in model.vocabulary,
                            "beyond_distance_2": damerau_levenshtein_distance(row["observed"], row["target"]) > 2}
                           for row in examples]
            audit = {**audit, "coverage": sum(coverage), "oov": sum(row["oov"] for row in diagnostics),
                     "beyond_distance_2": sum(row["beyond_distance_2"] for row in diagnostics),
                     "oov_and_beyond_distance_2": sum(all(row.values()) for row in diagnostics)}
            grid, m1, best, m1_top, selected_top = rank_grid(examples, ranks, contexts, coverage, self.guard)
            selected = ContextualCorrector(baseline, variants[best["alpha"]], context_weight=best["lambda"])
            names = report_results(self, model, examples, audit, ranks, contexts, coverage, diagnostics,
                                   grid, m1, best, m1_top, selected_top, selected)
            self.guard()
            resume = self.save_resume()
            status = {"status": "complete", "run_key": self.run_key,
                      "session_seconds_before_results_zip": perf_counter() - self.started,
                      "measured_at_utc": datetime.now(timezone.utc).isoformat()}
            names |= {BIGRAM, FIT_STATS, FIT_TIME, BENCHMARK, BUILD_AUDIT, STATE, IDENTITY, PREFLIGHT,
                      "metadata/environment.json", "models/m1_reference.json", "logs/cache_timing.json"}
            result = export_archive(
                self.output, self.work / RESULTS_NAME, names, "metadata/artifact_manifest.json",
                "spellcontext.phase7.complete", self.run_key, additional={"logs/status.json": json_bytes(status)},
                before_publish=self.guard,
            )
        except (BudgetExceeded, KeyboardInterrupt) as error:
            resume = self.save_resume()
            status = {"status": "incomplete", "reason": str(error) or "interrupted", "run_key": self.run_key,
                      "session_seconds": perf_counter() - self.started, "resume": resume}
            write_json(self.output / "logs/status.json", status)
            print(f"INCOMPLETE. Portable checkpoint: {resume['path']}")
            return status
        write_json(self.output / "logs/status.json", status)
        receipts = {"results": result, "resume": resume}
        write_json(self.output / "metadata/download_checksums.json", receipts)
        print(json.dumps(receipts, indent=2))
        return {**status, **receipts}
