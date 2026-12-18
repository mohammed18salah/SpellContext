"""Independently reconcile exported Phase 7 predictions and preserve Kaggle evidence."""

from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isclose
from pathlib import Path
import sqlite3
from zipfile import ZipFile

from import_phase5_evidence import ROOT, _preserve
from spellcontext.phase5_input import digest_file
from spellcontext.phase7_input import verify_zip
from spellcontext.phase7_run import BIGRAM, BENCHMARK, CACHE, STAGES, STATE, IDENTITY, PREFLIGHT
from spellcontext.phase7_tuning import json_bytes

EVIDENCE = ROOT / "evidence/experiments/phase7"
MODEL = ROOT / "artifacts/models/phase7/bigram_v1.json"
READY = ROOT / "kaggle/ready/phase7"
ARCHIVES = {"Results": "3c3697b62787626ed86d16f32a2efb5f98f79e77f458aaf8ca62835be663d024",
            "Resume": "f1e3e5ebc4cd0f1abd949f8957d412b743d32a7dc0fe9e4df5b5f3a87c57c275"}
EXPECTED = {"examples": 1544, "covered": 1200, "M1_top1": 767, "M1_top3": 987, "M2_top1": 882,
            "M2_top3": 1055, "fixes": 187, "regressions": 72}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(archive, name):
    return json.loads(archive.read(name))


def csv_rows(archive, name):
    return csv.DictReader(StringIO(archive.read(name).decode("utf-8"), newline=""))


def manifest(archive, name, kind):
    from spellcontext.phase5_input import checked_zip_members

    value = load(archive, name)
    checked_zip_members(archive, value["files"].keys() | {name})
    require(value["schema_version"] == 1 and value["kind"] == kind and archive.testzip() is None,
            f"unexpected or corrupt {kind} archive")
    require(all(sha256(archive.read(key)).hexdigest() == checksum for key, checksum in value["files"].items()),
            f"{kind} member checksum mismatch")
    return value


def audit_grid(result, config, totals):
    grid = load(result, "metrics/tuning_results.json")
    csv_grid = list(csv_rows(result, "metrics/tuning_results.csv"))
    expected = {(a, weight) for a in config["alpha"] for weight in config["context_weight"]}
    require(len(grid) == len(csv_grid) == 15 and {(g["alpha"], g["lambda"]) for g in grid} == expected,
            "incomplete Phase 7 tuning grid")
    n, coverage = totals["examples"], totals["covered"]
    base1, base3 = totals["M1_top1"], totals["M1_top3"]
    for row, exported in zip(grid, csv_grid, strict=True):
        require(exported == {key: str(value) for key, value in row.items()}, "grid CSV and JSON disagree")
        top1, top3 = row["top1_correct"], row["top3_correct"]
        require(row["examples"] == n and row["covered"] == coverage and 0 <= top1 <= top3 <= coverage
                and row["fixes"] - row["regressions"] == top1 - base1 and row["seconds"] >= 0,
                "grid count, delta or timing mismatch")
        for key, value in (("coverage", coverage/n), ("top1_accuracy", top1/n), ("top3_accuracy", top3/n),
                           ("covered_top1_accuracy", top1/coverage), ("covered_top3_accuracy", top3/coverage),
                           ("top1_delta_percentage_points", 100*(top1-base1)/n),
                           ("top3_delta_percentage_points", 100*(top3-base3)/n)):
            require(isclose(row[key], value, abs_tol=1e-12), f"grid metric mismatch: {key}")
        require(row["reused_m1_predictions"] == (row["lambda"] == 0), "incorrect zero-weight flag")
        if row["lambda"] == 0:
            require((top1, top3, row["fixes"], row["regressions"]) == (base1, base3, 0, 0), "zero-weight mismatch")
    winner = min(grid, key=lambda g: (-g["top1_correct"], -g["top3_correct"], g["lambda"], g["alpha"]))
    chosen = load(result, "models/best_config.json")
    require(all(chosen[key] == value for key, value in winner.items()) and (chosen["alpha"], chosen["lambda"]) == (.01, 1)
            and (chosen["top1_correct"], chosen["top3_correct"], chosen["fixes"], chosen["regressions"]) ==
            tuple(totals[k] for k in ("M2_top1", "M2_top3", "fixes", "regressions")), "selected grid row mismatch")
    return chosen


def audit_predictions(result, resume, development, fingerprint):
    sentences = development.read("phase6/validation/big.txt").decode().splitlines()
    source = {row["sentence_id"]: sentences[int(row["text_line"])-1]
              for row in csv_rows(development, "phase6/validation/big_sentences.csv")}
    pairs = {row["pair_id"]: (row["correct_normalized"], row["misspelling_normalized"])
             for row in csv_rows(development, "phase6/validation/birkbeck.csv")}
    benchmark = load(result, BENCHMARK)
    require(benchmark["split"] == "validation", "unexpected contextual benchmark split")
    examples = benchmark["examples"]
    with sqlite3.connect(":memory:") as database:
        database.deserialize(resume.read(CACHE))
        database.execute("PRAGMA trusted_schema=OFF")
        require(database.execute("PRAGMA quick_check").fetchone() == ("ok",), "checkpoint integrity")
        require(database.execute("SELECT fingerprint FROM identity").fetchall() == [(fingerprint,)], "checkpoint binding")
        query = dict(database.execute("SELECT observed,result FROM queries"))
    require(query.keys() == ({f"m1:{row['observed']}" for row in examples} | {f"ctx:{row['example_id']}" for row in examples}),
            "checkpoint coverage differs from the benchmark")
    m1 = load(result, "predictions/m1.json")
    m2 = load(result, "predictions/selected_m2.json")
    counts = Counter()
    require(all(len({row[key] for row in examples}) == len(examples) for key in ("sentence_id", "pair_id", "example_id")),
            "duplicate benchmark ID")
    for row, left, right in zip(examples, m1, m2, strict=True):
        sid, pid, eid, position, target, observed = (row[key] for key in ("sentence_id", "pair_id", "example_id", "position", "target", "observed"))
        require(eid == left["example_id"] == right["example_id"] and
                eid == sha256(json_bytes(["validation", sid, pid, position])).hexdigest(), "prediction or benchmark ID mismatch")
        original = row["original"].split()
        require(source[sid] == row["original"] and pairs[pid] == (target, observed) and original[position] == target
                and original[:position] + [observed] + original[position+1:] == row["corrupted"].split(), "source provenance mismatch")
        candidates = json.loads(query[f"m1:{observed}"])["records"]
        words = {candidate["word"] for candidate in candidates}
        covered = target in words
        require(left["candidate_count"] == right["candidate_count"] == len(words) and left["covered"] == right["covered"] == covered
                and left["top3"] == [item["word"] for item in candidates if item["log_score"] is not None][:3]
                and len(right["top3"]) <= 3 and len(set(right["top3"])) == len(right["top3"]) and set(right["top3"]) <= words,
                "rank or candidate mismatch")
        a, b = (target in item["top3"][:1] for item in (left, right))
        counts.update(examples=1, covered=covered, M1_top1=a, M2_top1=b,
                      M1_top3=target in left["top3"], M2_top3=target in right["top3"],
                      fixes=b and not a, regressions=a and not b)
    require(dict(counts) == EXPECTED, "unexpected Phase 7 validation totals")
    baseline = load(result, "metrics/contextual_m1.json")
    require((baseline["top1_correct"], baseline["top3_correct"], baseline["covered"], baseline["examples"]) ==
            tuple(counts[k] for k in ("M1_top1", "M1_top3", "covered", "examples")), "M1 metric mismatch")
    return dict(counts)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True, help="Local directory containing the Results and Resume archives")
    args = parser.parse_args()
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True, help="Local directory containing the Results and Resume archives")
    args = parser.parse_args()
    paths = {name: args.archive_dir / (f"SpellContext_Phase7_{name}.zip") for name in ARCHIVES}
    for name, path in paths.items():
        require(digest_file(path) == ARCHIVES[name], f"{name} source archive changed")
    release = json.loads((READY / "development_checksums.json").read_bytes())
    dev = READY / release["archive"]
    pin = release["manifest_sha256"]
    approved = verify_zip(dev, pin)
    with ZipFile(paths["Results"]) as result, ZipFile(paths["Resume"]) as resume, ZipFile(dev) as development:
        outer = manifest(result, "metadata/artifact_manifest.json", "spellcontext.phase7.complete")
        backup = manifest(resume, "manifest.json", "spellcontext.phase7.resume")
        identity = load(result, IDENTITY)
        key = identity["run_key"]
        require(key == outer["run_key"] == backup["run_key"] == sha256(json_bytes({k:v for k,v in identity.items() if k != "run_key"})).hexdigest()
                and identity["development_manifest_sha256"] == pin and identity["m1_sha256"] == approved["baseline_model_sha256"]
                and identity["phase6_manifest_sha256"] == approved["phase6_manifest_sha256"]
                and identity["dataset_id"] == approved["dataset_id"] and identity["data_class"] == "frozen development"
                and identity["configuration"] == load(development,"phase7_config.json"), "incompatible Phase 7 run identity")
        for field, prefixes in (("split_sha256", ("phase6/train/", "phase6/validation/")), ("source_file_sha256", ("phase6/shared/src/",))):
            require(identity[field] == {name:value["sha256"] for name,value in approved["files"].items() if name.startswith(prefixes)},
                    f"incorrect {field}")
        require(sha256(json_bytes(identity["source_file_sha256"])).hexdigest() == identity["code_sha256"], "code SHA mismatch")
        require(backup["files"].keys() == STAGES | {STATE, CACHE, IDENTITY, PREFLIGHT}
                and all(result.read(name) == resume.read(name) for name in backup["files"] if name != CACHE), "resume payload mismatch")
        require(load(result, "logs/status.json")["status"] == "complete", "Phase 7 run incomplete")
        stages = load(result, STATE)
        require(stages.keys() == STAGES and all(outer["files"][n] == h for n,h in stages.items()), "frozen stage hash mismatch")
        model = load(result, BIGRAM)
        require(model["run_key"] == key and model["payload_sha256"] == sha256(json_bytes(model["payload"])).hexdigest(), "bigram payload mismatch")
        fingerprint = sha256(json_bytes({"run_key":key,"benchmark_sha256":stages[BENCHMARK],"bigram_sha256":stages[BIGRAM]})).hexdigest()
        require(load(result, PREFLIGHT)["fingerprint"] == fingerprint, "preflight is from another experiment")
        counts = audit_predictions(result, resume, development, fingerprint)
        selection = audit_grid(result, identity["configuration"], counts)
        require((selection["m1_sha256"], selection["bigram_sha256"], selection["benchmark_sha256"], selection["run_key"]) ==
                (identity["m1_sha256"], stages[BIGRAM], stages[BENCHMARK], key), "best configuration provenance")
        for name in result.namelist():
            _preserve(EVIDENCE / name, result.read(name))
        _preserve(MODEL, result.read(BIGRAM))
    for path in paths.values():
        _preserve(EVIDENCE / "archives" / path.name, path.read_bytes())
    receipt = {"run_key": key, "partition": "validation", "archive_sha256": ARCHIVES, "grid_configurations": 15,
               "development_manifest_sha256": pin, "m1_sha256": identity["m1_sha256"], "bigram_sha256": stages[BIGRAM],
               "benchmark_sha256": stages[BENCHMARK], "selected": {"alpha": selection["alpha"], "lambda": selection["lambda"]},
               "primary": counts}
    _preserve(EVIDENCE / "independent_verification.json", json_bytes(receipt))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
