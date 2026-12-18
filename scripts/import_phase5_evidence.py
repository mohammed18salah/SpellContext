"""Import audited Kaggle artifacts without fitting or scoring real data locally."""

from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spellcontext.data_sources import sha256_file, write_json
from spellcontext.model_artifact import load_model_artifact
from spellcontext.phase5_input import RESUME_FILES, checked_zip_members, verify_development_zip
from spellcontext.phase5_reporting import RESULT_FILES

EVIDENCE = ROOT / "evidence/experiments/phase5"
MODEL = ROOT / "artifacts/models/phase5/noisy_channel.json"
ARCHIVE_HASHES = {
    "Results": "6774a3c52f5b52ec570292260ad47b1b1b0bc2f7ba61f0687a2421676b59396c",
    "Resume": "91f4586ad9cb548ea168556d6b5b13e75517957b85e1dfe2c75d9b48432fa79e",
}
EXPECTED = {"M0_top1": 1320, "M0_top3": 1847, "M1_top1": 2031, "M1_top3": 2440,
            "covered": 2819, "beyond_distance_2": 2169, "oov": 433}


def _archive_manifest(archive, filename, members, kind):
    checked_zip_members(archive, members | {filename})
    manifest = json.loads(archive.read(filename))
    if (manifest["schema_version"] != 1 or manifest["kind"] != kind
            or set(manifest["files"]) != members):
        raise ValueError(f"unexpected {kind} manifest")
    if archive.testzip() is not None:
        raise ValueError(f"{kind} failed CRC")
    for name, checksum in manifest["files"].items():
        if sha256(archive.read(name)).hexdigest() != checksum:
            raise ValueError(f"archive checksum mismatch: {name}")
    return manifest


def _rows(archive, name):
    return csv.DictReader(io.StringIO(archive.read(name).decode("utf-8"), newline=""))


def _flag(value):
    if value not in ("True", "False"):
        raise ValueError("invalid prediction flag")
    return value == "True"


def audit_predictions(result, development, vocabulary):
    validation = {row["pair_id"]: (row["misspelling_normalized"], row["correct_normalized"])
                  for row in _rows(development, "validation/birkbeck.csv")}
    training_forms = {row["misspelling_normalized"] for row in _rows(development, "train/birkbeck.csv")}
    counts, unseen = Counter(), Counter()
    seen_ids = set()
    for row in _rows(result, "predictions/validation_predictions.csv"):
        pair_id, observed, gold = row["pair_id"], row["observed"], row["target"]
        if pair_id in seen_ids or validation.get(pair_id) != (observed, gold):
            raise ValueError(f"prediction row differs from frozen validation: {pair_id}")
        seen_ids.add(pair_id)
        values = {"pairs": 1}
        for model in ("M0", "M1"):
            top = json.loads(row[f"{model}_top3"])
            if not isinstance(top, list) or len(top) > 3 or len(top) != len(set(top)):
                raise ValueError(f"invalid Top-3 list for {pair_id}")
            for k in (1, 3):
                hit = gold in top[:k]
                if hit != _flag(row[f"{model}_top{k}_correct"]):
                    raise ValueError(f"incorrect saved correctness flag for {pair_id}")
                values[f"{model}_top{k}"] = hit
        covered = _flag(row["covered"])
        beyond = int(row["edit_distance"]) > 2
        oov = gold not in vocabulary
        if (beyond != _flag(row["beyond_radius"]) or oov == _flag(row["target_in_vocabulary"])
                or (not oov and not beyond and not covered) != _flag(row["eligible_retrieval_failure"])
                or (observed not in training_forms) != _flag(row["unseen_observed_in_train"])
                or any(values[f"{model}_top3"] for model in ("M0", "M1")) and not covered):
            raise ValueError(f"invalid retrieval diagnostics for {pair_id}")
        values.update(covered=covered, beyond_distance_2=beyond, oov=oov,
                      oov_beyond_overlap=oov and beyond, empty_candidates=int(row["candidate_count"]) == 0,
                      eligible_retrieval_failure=not oov and not beyond and not covered)
        counts.update(values)
        if observed not in training_forms:
            unseen.update(values)
    if len(seen_ids) != len(validation) or counts["pairs"] != 5266 or any(counts[k] != v for k, v in EXPECTED.items()):
        raise ValueError("validation aggregates or denominator differ from the verified run")
    metrics = json.loads(result.read("metrics/validation_metrics.json"))
    if metrics["partition"] != "validation" or metrics["data_class"] != "frozen":
        raise ValueError("expected frozen validation metrics")
    for key, totals in (("primary", counts), ("unseen_observed_in_train", unseen)):
        cohort = metrics[key]
        for model in ("M0", "M1"):
            for level in ("top1", "top3"):
                for slice_name, denominator in ((level, totals["pairs"]), (level + "_covered", totals["covered"])):
                    expected = {"count": totals[f"{model}_{level}"], "denominator": denominator,
                                "percent": 100 * totals[f"{model}_{level}"] / denominator}
                    if cohort["models"][model][slice_name] != expected:
                        raise ValueError("saved metric disagrees with exported predictions")
        for name, lookup in (("candidate_coverage", "covered"), ("beyond_distance_2", "beyond_distance_2"),
                             ("out_of_vocabulary", "oov"), ("oov_beyond_overlap", "oov_beyond_overlap"),
                             ("empty_candidates", "empty_candidates"), ("eligible_retrieval_failure", "eligible_retrieval_failure")):
            expected = {"count": totals[lookup], "denominator": totals["pairs"],
                        "percent": 100 * totals[lookup] / totals["pairs"]}
            if cohort["diagnostics"][name] != expected:
                raise ValueError("saved candidate diagnostics disagree with exported predictions")
    return {"primary": dict(counts), "unseen_observed_in_train": dict(unseen)}


def _preserve(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"refusing to replace different evidence: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True, help="Local directory containing the Results and Resume archives")
    args = parser.parse_args()
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True, help="Local directory containing the Results and Resume archives")
    args = parser.parse_args()
    archive_paths = {kind: args.archive_dir / (f"SpellContext_Phase5_{kind}.zip") for kind in ARCHIVE_HASHES}
    for kind, path in archive_paths.items():
        if sha256_file(path) != ARCHIVE_HASHES[kind]:
            raise ValueError(f"{kind} source archive does not match the previously verified hash")
    development = ROOT / "kaggle/ready/SpellContext_Development.zip"
    pin = json.loads((development.parent / "development_checksums.json").read_text())["manifest_sha256"]
    manifest = verify_development_zip(development, pin)
    with ZipFile(archive_paths["Results"]) as result, ZipFile(archive_paths["Resume"]) as resume, ZipFile(development) as dev:
        result_manifest = _archive_manifest(result, "metadata/artifact_manifest.json", RESULT_FILES,
                                            "spellcontext.phase5.complete")
        resume_manifest = _archive_manifest(resume, "manifest.json", RESUME_FILES, "spellcontext.phase5.resume")
        identity = json.loads(result.read("metadata/run_identity.json"))
        key = identity.pop("run_key")
        if (key != result_manifest["run_key"] or key != resume_manifest["run_key"]
                or sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != key
                or identity["package_manifest_sha256"] != pin or identity["input_files"] != manifest["files"]
                or any(result.read(name) != resume.read(name) for name in RESUME_FILES)):
            raise ValueError("run provenance or resume payload mismatch")
        status = json.loads(result.read("logs/validation_status.json"))
        if status["status"] != "complete" or status["expected_pairs"] != 5266 or status["covered_checkpoint_pairs"] != 5266:
            raise ValueError("run did not complete the frozen validation split")
        receipt = json.loads(result.read("metadata/model_checksums.json"))
        model_bytes = result.read("models/noisy_channel.json")
        envelope = json.loads(model_bytes)
        model_metadata = envelope["payload"]["metadata"]
        if (receipt["run_key"] != key or sha256(model_bytes).hexdigest() != receipt["sha256"]
                or receipt["payload_sha256"] != envelope["payload_sha256"] or model_metadata["run_key"] != key
                or model_metadata["training_data_sha256"] != {name: manifest["files"][name]["sha256"]
                    for name in ("train/big.txt", "train/birkbeck.csv")}):
            raise ValueError("fitted model metadata or hash mismatch")
        verification = audit_predictions(result, dev, set(envelope["payload"]["unigram"]["vocabulary"]))
        for name in result.namelist():
            _preserve(EVIDENCE / name, result.read(name))
        _preserve(MODEL, model_bytes)
        unigram, error, _ = load_model_artifact(MODEL)
        if unigram.total_tokens != 765773 or error.training_stats.used != 13956:
            raise ValueError("unexpected frozen training statistics")
    for path in archive_paths.values():
        _preserve(EVIDENCE / "archives" / path.name, path.read_bytes())
    record = {"run_key": key, "partition": "validation", "archive_sha256": ARCHIVE_HASHES,
              "model_sha256": receipt["sha256"], "development_manifest_sha256": pin, **verification}
    write_json(EVIDENCE / "independent_verification.json", record)
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
