"""Run the locked isolated and contextual final comparisons on Kaggle."""

from collections import defaultdict
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform
from time import perf_counter
from zipfile import ZipFile

from .bigram_model import END, START, BigramLanguageModel
from .candidate_generator import CandidateGenerator
from .contextual_benchmark import BENCHMARK_LABEL, HeldOutSentence, build_contextual_benchmark
from .contextual_corrector import ContextualCorrector
from .edit_distance import damerau_levenshtein_distance
from .model_artifact import load_model_artifact
from .noisy_channel import NoisyChannelCorrector
from .phase5_input import checked_zip_members, digest_file
from .phase5_validation import Checkpoint
from .phase7_tuning import atomic_bytes, export_archive, json_bytes, pack_rank, read_json, unpack_rank, write_json
from .phase8_metrics import spelling_pairs

OUTPUT = "SpellContext_Phase8"
RESULTS = "SpellContext_Phase8_Results.zip"
RESUME = "SpellContext_Phase8_Resume.zip"
BENCHMARK = "benchmark/contextual_test.json"
FREEZE = "metadata/frozen_benchmark.json"
STATE = "metadata/run_identity.json"
CACHE = "predictions/checkpoint.sqlite3"
RESUMABLE = {STATE, CACHE, BENCHMARK, FREEZE}


class BudgetReached(RuntimeError):
    """The workflow session budget elapsed."""


def _hash(value):
    return sha256(json_bytes(value)).hexdigest()


def _read_sentences(root):
    text = (root / "test/big.txt").read_text(encoding="utf-8").splitlines()
    with (root / "test/big_sentences.csv").open(encoding="utf-8", newline="") as stream:
        ids = list(csv.DictReader(stream))
    if len(text) != len(ids) or any(int(row["text_line"]) != n for n, row in enumerate(ids, 1)):
        raise ValueError("final Norvig sentence IDs are not aligned")
    return [HeldOutSentence(row["sentence_id"], tuple(line.split())) for row, line in zip(ids, text, strict=True)]


def _make_benchmark(sentences, pairs):
    built = build_contextual_benchmark(sentences, pairs, sentence_split="test", pair_split="test", seed=42)
    examples = []
    for row in built.examples:
        examples.append({"example_id": _hash([row.split, row.sentence_id, row.pair_id, row.position]),
                         "sentence_id": row.sentence_id, "pair_id": row.pair_id, "position": row.position,
                         "observed": row.observed, "target": row.target, "original": " ".join(row.original),
                         "corrupted": " ".join(row.corrupted), "left": row.original[row.position - 1] if row.position else START,
                         "right": row.original[row.position + 1] if row.position + 1 < len(row.original) else END})
    if not examples:
        raise ValueError("the final contextual construction produced no usable examples")
    selected_targets = {row["target"] for row in examples}
    unmatched_targets = {pair.target for pair in pairs} - selected_targets
    audit = {**built.audit, "matched_pairs": len(examples), "unmatched_pairs": len(pairs) - len(examples),
             "unique_observed": len({r["observed"] for r in examples}),
             "selected_target_words": sorted(selected_targets), "unmatched_target_words": sorted(unmatched_targets),
             "unmatched_unique_targets": len(unmatched_targets)}
    return {"schema_version": 1, "split": "test", "label": BENCHMARK_LABEL, "source_text": "normalized Norvig sentences",
            "examples": examples, "construction": audit}


def _top(records):
    return [row["word"] for row in records if row["log_score"] is not None][:3]


def _trace(records, words):
    return [row for row in records if row["word"] in words]


class FinalEvaluation:
    def __init__(self, root, manifest, pin, inputs, work):
        self.start = perf_counter()
        self.root, self.work, self.output = root, work, work / OUTPUT
        if not manifest["synthetic"] and (platform.system() != "Linux" or work.resolve() != Path("/kaggle/working")):
            raise ValueError("use the frozen real package inside the Kaggle Linux working directory")
        self.frozen = read_json(root / "metadata/frozen_experiment.json")
        self.selection = read_json(root / "models/selected_m2.json")
        if ((self.frozen["schema_version"], self.frozen["seed"], self.frozen["split"], self.frozen["max_distance"],
             self.frozen["include_original"], self.frozen["ranking"]) != (
            1, 42, "test", 2, False, ["descending_log_score", "ascending_edit_distance", "lexical_word"],
        ) or (self.selection["alpha"], self.selection["lambda"], self.selection["selection_split"]) != (.01, 1.0, "validation")
                or (self.frozen["alpha"], self.frozen["lambda"]) != (.01, 1.0)):
            raise ValueError("final evaluation settings differ from the frozen protocol")
        recorded = {key: manifest["files"][name]["sha256"] for key, name in (
            ("m1_sha256", "models/noisy_channel.json"), ("bigram_sha256", "models/bigram_v1.json"),
            ("protocol_sha256", "evaluation_protocol.md"), ("selection_sha256", "models/selected_m2.json"),
        )}
        if any(self.frozen[key] != value for key, value in recorded.items()):
            raise ValueError("locked artifact hash disagrees with the package")
        if any(self.selection[key] != recorded[key] for key in ("m1_sha256", "bigram_sha256")):
            raise ValueError("selected setting refers to different frozen models")
        sources = {name: value["sha256"] for name, value in manifest["files"].items() if name.startswith("shared/src/")}
        tests = {name: value["sha256"] for name, value in manifest["files"].items() if name.startswith("test/")}
        if self.frozen["source_sha256"] != _hash(sources) or self.frozen["origins"]["test_split_sha256"] != tests:
            raise ValueError("locked test split or source hashes differ")
        self.identity = {"package_manifest_sha256": pin, "dataset_id": manifest["dataset_id"], "split": "test",
                         "data_class": "synthetic fixture" if manifest["synthetic"] else "frozen final test",
                         "frozen": self.frozen, "test_split_sha256": tests}
        self.run_key = _hash(self.identity)
        self.identity["run_key"] = self.run_key
        self.budget = self.frozen["runtime_budget_seconds"]
        if self.budget <= 0:
            raise ValueError("session budget must be positive")
        for name in ("metrics", "predictions", "benchmark", "charts", "logs", "metadata", "report"):
            (self.output / name).mkdir(parents=True, exist_ok=True)
        if not (self.output / STATE).exists():
            self.restore(inputs)
        if (self.output / STATE).exists() and read_json(self.output / STATE) != self.identity:
            raise ValueError("existing working directory belongs to an incompatible experiment")
        write_json(self.output / STATE, self.identity)
        from importlib.metadata import version

        write_json(self.output / "metadata/environment.json", {"python": platform.python_version(),
                   "platform": platform.platform(), "matplotlib": version("matplotlib"), "seed": 42})
        atomic_bytes(self.output / "metadata/evaluation_protocol.md", (root / "evaluation_protocol.md").read_bytes())
        print(f"Final evaluation package verified. Dataset {manifest['dataset_id']}, run {self.run_key[:12]}.")

    def guard(self):
        if perf_counter() - self.start >= self.budget:
            raise BudgetReached("configured evaluation session budget reached")

    def restore(self, inputs):
        resumes = sorted(inputs.rglob(RESUME))
        if not resumes:
            return
        if len(resumes) != 1:
            raise ValueError("attach at most one Phase 8 resume ZIP")
        with ZipFile(resumes[0]) as archive:
            marker = json.loads(archive.read("manifest.json"))
            files = marker["files"]
            if (marker["kind"], marker["schema_version"], marker["run_key"]) != (
                "spellcontext.phase8.resume", 1, self.run_key,
            ) or STATE not in files or not files.keys() <= RESUMABLE:
                raise ValueError("incompatible final evaluation resume archive")
            checked_zip_members(archive, files.keys() | {"manifest.json"})
            contents = {name: archive.read(name) for name in files}
            if (any(sha256(body).hexdigest() != files[name] for name, body in contents.items())
                    or json.loads(contents[STATE]) != self.identity):
                raise ValueError("resume archive SHA256 or identity mismatch")
            for name, body in contents.items():
                atomic_bytes(self.output / name, body)
        print("Restored compatible final evaluation checkpoint.")

    def snapshot(self):
        names = {STATE}
        if (self.output / FREEZE).exists():
            names |= {FREEZE, BENCHMARK}
            if (self.output / CACHE).exists():
                names.add(CACHE)
        return export_archive(self.output, self.work / RESUME, names, "manifest.json", "spellcontext.phase8.resume", self.run_key)

    def existing_results(self):
        destination = self.work / RESULTS
        if not destination.exists():
            return None
        manifest_name = "metadata/artifact_manifest.json"
        with ZipFile(destination) as archive:
            manifest = json.loads(archive.read(manifest_name))
            if (manifest["kind"], manifest["schema_version"], manifest["run_key"]) != (
                "spellcontext.phase8.complete", 1, self.run_key,
            ):
                raise ValueError("existing results belong to a different final evaluation")
            checked_zip_members(archive, manifest["files"].keys() | {manifest_name})
            if any(sha256(archive.read(name)).hexdigest() != value for name, value in manifest["files"].items()):
                raise ValueError("existing final results archive failed verification")
            status = json.loads(archive.read("logs/status.json"))
        if not all((self.output / name).is_file() for name in (BENCHMARK, FREEZE, CACHE, "report/summary.md")):
            raise ValueError("verified results ZIP exists without its local output and checkpoint directory")
        results = {"path": str(destination), "bytes": destination.stat().st_size, "sha256": digest_file(destination)}
        return {**status, "results": results, "resume": self.snapshot()}

    def load_models(self):
        m1_path = self.root / "models/noisy_channel.json"
        m1 = read_json(m1_path)["payload"]
        if any(_hash(value) != self.frozen[key] for key, value in (
            ("unigram_sha256", m1["unigram"]), ("vocabulary_sha256", m1["unigram"]["vocabulary"]),
            ("error_model_sha256", m1["error_model"]),
        )):
            raise ValueError("frozen unigram, vocabulary, or channel hash mismatch")
        prior, channel, _ = load_model_artifact(m1_path)
        envelope = read_json(self.root / "models/bigram_v1.json")
        if (envelope["kind"] != "spellcontext.bigram" or envelope["schema_version"] != 1
                or envelope["payload_sha256"] != _hash(envelope["payload"]) or envelope["run_key"] != self.selection["run_key"]):
            raise ValueError("invalid or incompatible frozen bigram artifact")
        bigram = BigramLanguageModel.from_dict(envelope["payload"])
        if bigram.alpha != self.selection["alpha"] or asdict(channel.config) != self.frozen["error_parameters"]:
            raise ValueError("frozen smoothing or channel parameters mismatch")
        generator = CandidateGenerator(prior.vocabulary, max_distance=2)
        m1_corrector = NoisyChannelCorrector(generator, prior, channel, include_original=False)
        m2_corrector = ContextualCorrector(m1_corrector, bigram, context_weight=self.selection["lambda"])
        return generator, m1_corrector, m2_corrector

    def inputs(self):
        pairs = spelling_pairs((self.root / "test/birkbeck.csv").read_bytes())
        sentences = _read_sentences(self.root)
        counts = {"pairs": len(pairs), "sentences": len(sentences), "tokens": sum(len(row.tokens) for row in sentences)}
        if (counts != self.frozen["test_counts"] or len({row.pair_id for row in pairs}) != len(pairs)
                or any(not row.pair_id or row.target == row.observed for row in pairs)):
            raise ValueError("unexpected final split counts or invalid held-out pair IDs")
        if (self.output / FREEZE).exists():
            receipt = read_json(self.output / FREEZE)
            if receipt != {"sha256": digest_file(self.output / BENCHMARK), "run_key": self.run_key}:
                raise ValueError("frozen contextual benchmark checksum mismatch")
            benchmark = read_json(self.output / BENCHMARK)
        else:
            self.guard()
            benchmark = _make_benchmark(sentences, pairs)
            write_json(self.output / BENCHMARK, benchmark)
            write_json(self.output / FREEZE, {"sha256": digest_file(self.output / BENCHMARK), "run_key": self.run_key})
        return pairs, benchmark

    def score(self, generator, m1, m2, pairs, benchmark):
        examples = benchmark["examples"]
        fingerprint = _hash({"run_key": self.run_key, "benchmark_sha256": digest_file(self.output / BENCHMARK)})
        checkpoint = Checkpoint(self.output / CACHE, fingerprint)
        observed_targets, benchmark_targets = defaultdict(set), defaultdict(set)
        for pair in pairs:
            observed_targets[pair.observed].add(pair.target)
        for row in examples:
            benchmark_targets[row["observed"]].add(row["target"])
        expected = {f"iso:{word}" for word in observed_targets} | {f"ctx:{row['example_id']}" for row in examples}
        if not checkpoint.results.keys() <= expected:
            raise ValueError("checkpoint contains incompatible final-evaluation rows")
        print(f"Isolated final test: {len(pairs):,} pairs. Frozen contextual final test: {len(examples):,} examples.")
        print(f"Resuming with {len(checkpoint.results):,} committed queries of {len(expected):,}.")

        def advance(index):
            if index % 100 == 0:
                print(f"Processed {index:,}/{len(expected):,} final-test queries")
            if index % 500 == 0:
                self.snapshot()

        for index, word in enumerate(sorted(observed_targets), 1):
            self.guard()
            key = f"iso:{word}"
            if key not in checkpoint.results:
                start = perf_counter()
                candidates = generator.generate(word, include_original=False)
                after_retrieval = perf_counter()
                baseline = m1.rank_candidates(word, candidates, mode="M0")
                after_m0 = perf_counter()
                channel = m1.rank_candidates(word, candidates, mode="M1")
                after_m1 = perf_counter()
                lookup = (after_retrieval - start)*1000
                checkpoint.store(key, {"M0": pack_rank(baseline), "M1": pack_rank(channel),
                                      "latency_ms": {"retrieval": lookup, "M0": lookup+(after_m0-after_retrieval)*1000,
                                                     "M1": lookup+(after_m1-after_m0)*1000}})
            advance(index)
        for index, row in enumerate(examples, len(observed_targets)+1):
            self.guard()
            key = f"ctx:{row['example_id']}"
            if key not in checkpoint.results:
                baseline = unpack_rank(checkpoint.results[f"iso:{row['observed']}"]["M1"])
                start = perf_counter()
                ranked = m2.rerank(baseline, left=row["left"], right=row["right"])
                elapsed = (perf_counter()-start)*1000
                top = [candidate.word for candidate in ranked if isfinite(candidate.log_score)][:3]
                words = {row["target"], *top, *_top(pack_rank(baseline))}
                scores = [{**pack_rank([candidate.baseline])[0], "left_log_probability": candidate.left_log_probability,
                           "right_log_probability": candidate.right_log_probability, "weighted_context": candidate.context_weight*candidate.context_score,
                           "m2_log_score": candidate.log_score if isfinite(candidate.log_score) else None,
                           "m2_rank": candidate.rank} for candidate in ranked if candidate.word in words]
                checkpoint.store(key, {"top3": top, "score_components": scores, "rerank_ms": elapsed})
            advance(index)
        if checkpoint.results.keys() != expected:
            raise ValueError("final evaluation checkpoint is incomplete")
        self.snapshot()

        def common(row):
            observed, target = row["observed"], row["target"]
            cold = checkpoint.results[f"iso:{observed}"]
            distance = damerau_levenshtein_distance(observed, target)
            return {**row, "edit_distance": distance, "beyond": distance > 2, "oov": target not in generator.vocabulary,
                    "candidate_count": len(cold["M1"]), "covered": any(item["word"] == target for item in cold["M1"]),
                    "observed_targets": sorted(observed_targets[observed]), "cold_ms": cold["latency_ms"]}, cold

        development_forms = set((self.root / "metadata/development_observed_sha256.txt").read_text().splitlines())
        if len(development_forms) != self.frozen["development_observed_count"]:
            raise ValueError("development observed-form digest count mismatch")
        isolated, contextual = [], []
        for pair in sorted(pairs, key=lambda item: item.pair_id):
            row, cold = common(asdict(pair))
            rankings = {model: _top(cold[model]) for model in ("M0", "M1")}
            words = {pair.target, *rankings["M0"], *rankings["M1"]}
            isolated.append({**row, "rankings": rankings, "scores": {model: _trace(cold[model], words) for model in rankings},
                             "unseen_observed_in_development": sha256(pair.observed.encode()).hexdigest() not in development_forms})
        for example in examples:
            row, cold = common(example)
            result = checkpoint.results[f"ctx:{row['example_id']}"]
            contextual.append({**row, "rankings": {"M1": _top(cold["M1"]), "M2": result["top3"]},
                               "scores": result["score_components"], "m2_rerank_ms": result["rerank_ms"],
                               "benchmark_targets": len(benchmark_targets[row["observed"]])})
        write_json(self.output / "logs/checkpoint.json", {"fingerprint": fingerprint, "state": "complete", "queries": len(expected),
                   "isolated_unique_observations": len(observed_targets), "contextual_examples": len(examples)})
        return isolated, contextual

    def execute(self):
        from .phase8_reporting import publish

        saved = self.existing_results()
        if saved is not None:
            print("Reusing verified complete final results from this working session.")
            return saved
        try:
            self.guard()
            generator, m1, m2 = self.load_models()
            pairs, benchmark = self.inputs()
            self.snapshot()
            isolated, contextual = self.score(generator, m1, m2, pairs, benchmark)
            names = publish(self, isolated, contextual, benchmark, m2)
            self.guard()
            backup = self.snapshot()
            status = {"status": "complete", "run_key": self.run_key, "test_pairs": len(isolated),
                      "contextual_examples": len(contextual), "session_seconds_before_archive": perf_counter()-self.start,
                      "recorded_at_utc": datetime.now(timezone.utc).isoformat()}
            names |= {BENCHMARK, FREEZE, STATE, "metadata/environment.json", "metadata/evaluation_protocol.md", "logs/checkpoint.json"}
            result = export_archive(self.output, self.work / RESULTS, names, "metadata/artifact_manifest.json",
                                    "spellcontext.phase8.complete", self.run_key,
                                    additional={"logs/status.json": json_bytes(status)}, before_publish=self.guard)
        except (BudgetReached, KeyboardInterrupt) as error:
            backup = self.snapshot()
            status = {"status": "incomplete", "reason": str(error) or "interrupted", "run_key": self.run_key,
                      "resume": backup, "session_seconds": perf_counter()-self.start}
            write_json(self.output / "logs/status.json", status)
            return status
        receipts = {"results": result, "resume": backup}
        write_json(self.output / "metadata/download_checksums.json", receipts)
        write_json(self.output / "logs/status.json", status)
        return {**status, **receipts}
