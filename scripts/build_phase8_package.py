"""Pin the final evaluation release to approved data, fitted artifacts, and protocol."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from import_phase7_evidence import EVIDENCE, MODEL, ROOT, require
from import_phase5_evidence import EVIDENCE as BASE_EVIDENCE, MODEL as M1_MODEL
from build_phase7_package import verified_phase6
from spellcontext.phase5_input import SPLIT_FILES, checked_zip_members, digest_file
from spellcontext.phase8_input import KIND, PACKAGE, verify_zip
from spellcontext.phase7_tuning import json_bytes, write_archive

DESTINATION = ROOT / "kaggle/ready/phase8" / PACKAGE
PROTOCOL = ROOT / "docs/FINAL_EVALUATION_PROTOCOL.md"
EVAL_COUNTS = {"pairs": 5219, "sentences": 8702, "tokens": 162114}
ALGORITHMS = ("__init__", "_probability", "bigram_model", "candidate_generator", "contextual_benchmark",
              "contextual_corrector", "data_sources", "datasets", "edit_alignment", "edit_distance", "error_model",
              "model_artifact", "noisy_channel", "phase5_input", "phase5_validation", "unigram_model",
              "phase7_tuning", "phase8_metrics", "phase8_reporting", "phase8_run")


def build(destination, data, m1, bigram, selection, development_pair_inputs, validation, origins, counts, *, synthetic=False,
          budget=21600):
    from spellcontext.phase8_metrics import spelling_pairs

    require(set(data) == {f"test/{name}" for name in SPLIT_FILES}, "unexpected final split inventory")
    prior = json.loads(m1)["payload"]["unigram"]
    channel = json.loads(m1)["payload"]["error_model"]
    vocabulary = prior["vocabulary"]
    require(vocabulary == json.loads(bigram)["payload"]["vocabulary"], "M1 and Phase 7 vocabulary mismatch")
    source = {f"shared/src/spellcontext/{module}.py": (ROOT / f"src/spellcontext/{module}.py").read_bytes() for module in ALGORITHMS}
    paths = {name: sha256(body).hexdigest() for name, body in source.items()}
    forms = sorted({sha256(pair.observed.encode()).hexdigest() for body in development_pair_inputs for pair in spelling_pairs(body)})
    freeze = {"schema_version": 1, "seed": 42, "split": "test", "max_distance": 2, "include_original": False,
              "ranking": ["descending_log_score", "ascending_edit_distance", "lexical_word"],
              "alpha": selection["alpha"], "lambda": selection["lambda"], "test_counts": counts,
              "unigram_sha256": sha256(json_bytes(prior)).hexdigest(), "vocabulary_sha256": sha256(json_bytes(vocabulary)).hexdigest(),
              "error_model_sha256": sha256(json_bytes(channel)).hexdigest(), "error_parameters": channel["config"],
              "unigram_alpha": prior["alpha"], "unknown_policy": prior["unknown_policy"], "vocabulary_size": len(vocabulary),
              "m1_sha256": sha256(m1).hexdigest(), "bigram_sha256": sha256(bigram).hexdigest(),
              "selection_sha256": sha256(json_bytes(selection)).hexdigest(), "protocol_sha256": digest_file(PROTOCOL),
              "development_observed_count": len(forms), "source_sha256": sha256(json_bytes(paths)).hexdigest(),
              "origins": origins, "runtime_budget_seconds": budget}
    entries = {**data, **source, "shared/requirements.txt": b"matplotlib>=3.10,<4\n",
               "models/noisy_channel.json": m1, "models/bigram_v1.json": bigram,
               "models/selected_m2.json": json_bytes(selection), "evaluation_protocol.md": PROTOCOL.read_bytes(),
               "metadata/frozen_experiment.json": json_bytes(freeze), "metadata/validation_reference.json": json_bytes(validation),
               "metadata/development_observed_sha256.txt": ("\n".join(forms) + "\n").encode()}
    manifest = {"schema_version": 1, "kind": KIND, "split": "test", "synthetic": synthetic, "dataset_id": origins["dataset_id"],
                "files": {name: {"bytes": len(body), "sha256": sha256(body).hexdigest()} for name, body in entries.items()}}
    raw = json_bytes(manifest)
    write_archive(destination, {**entries, "manifest.json": raw})
    pin = sha256(raw).hexdigest()
    verify_zip(destination, pin, synthetic=synthetic)
    return {"manifest_sha256": pin, "archive_sha256": digest_file(destination), "archive": destination.name,
            "files": len(entries)+1, "bytes": destination.stat().st_size, **freeze}


def production_inputs():
    frozen, verified_m1 = verified_phase6()
    phase7 = json.loads((EVIDENCE / "independent_verification.json").read_bytes())
    selection = json.loads((EVIDENCE / "models/best_config.json").read_bytes())
    require(phase7["m1_sha256"] == verified_m1["model_sha256"] == digest_file(M1_MODEL)
            and phase7["bigram_sha256"] == digest_file(MODEL) == selection["bigram_sha256"]
            and phase7["run_key"] == selection["run_key"] and (selection["alpha"], selection["lambda"]) == (.01, 1),
            "frozen model or selected setting mismatch")
    # Use the originally exported final test archive and verify the unchanged workspace copies.
    evaluation = ROOT / "kaggle/export/spellcontext-evaluation.zip"
    historical = json.loads((ROOT / "evidence/logs/phase5_frozen_sha256.json").read_bytes())["unchanged_frozen_paths"]
    dataset_stats = ROOT / "data/processed/dataset_stats.json"
    require(digest_file(dataset_stats) == historical["data/processed/dataset_stats.json"], "frozen test metadata changed")
    stats = json.loads(dataset_stats.read_bytes())
    counts = stats["big_txt"]["split_counts"]["test"]
    require({"pairs": stats["birkbeck"]["counts"]["test"]["pairs"], "sentences": counts["sentences"], "tokens": counts["tokens"]} == EVAL_COUNTS,
            "unexpected frozen test metadata counts")
    require(digest_file(evaluation) == historical["kaggle/export/spellcontext-evaluation.zip"], "final split archive changed")
    with ZipFile(evaluation) as archive:
        names = {f"test/{name}" for name in SPLIT_FILES}
        checked_zip_members(archive, names | {"manifest.json"})
        data = {name: archive.read(name) for name in names}
        source = json.loads(archive.read("manifest.json"))
    for name, body in data.items():
        path = f"data/splits/{name}"
        require(sha256(body).hexdigest() == historical[path] == digest_file(ROOT / path), f"frozen final split mismatch: {name}")
    meta = json.loads(frozen["manifest.json"])
    require(source["dataset_id"] == meta["dataset_id"], "test and development dataset identifiers differ")
    previous_sources = json.loads((EVIDENCE / "metadata/experiment.json").read_bytes())["source_file_sha256"]
    for module in ("phase5_input", "phase7_tuning"):
        name = f"src/spellcontext/{module}.py"
        require(digest_file(ROOT / name) == previous_sources[f"phase6/shared/{name}"], f"verified Phase 7 source changed: {name}")
    origins = {"dataset_id": meta["dataset_id"], "corpus_source_sha256": meta["source_sha256"],
               "phase5_run_key": verified_m1["run_key"], "phase7_run_key": phase7["run_key"],
               "phase7_validation_receipt_sha256": digest_file(EVIDENCE / "independent_verification.json"),
               "phase7_archived_selection_sha256": digest_file(EVIDENCE / "models/best_config.json"),
               "historical_test_archive_sha256": digest_file(evaluation),
               "test_split_sha256": {name: historical[f"data/splits/{name}"] for name in data}}
    minimal_config = {key: selection[key] for key in ("alpha", "lambda", "selection_split", "rule", "m1_sha256",
                                                      "bigram_sha256", "benchmark_sha256", "run_key")}
    validation = {"isolated": verified_m1["primary"], "contextual": phase7["primary"],
                  "labels": {"isolated": "Observed Birkbeck validation errors", "contextual": "Synthetic contextual validation"}}
    return data, M1_MODEL.read_bytes(), MODEL.read_bytes(), minimal_config, [frozen[f"{k}/birkbeck.csv"] for k in ("train", "validation")], validation, origins


def main():
    receipt = build(DESTINATION, *production_inputs(), EVAL_COUNTS)
    (DESTINATION.parent / "evaluation_checksums.json").write_bytes(json_bytes(receipt))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
