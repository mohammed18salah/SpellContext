"""Verify and archive the completed Kaggle run using saved predictions only."""

from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal, localcontext
from hashlib import sha256
import json
from math import comb, isclose
from pathlib import Path
import sqlite3
from zipfile import ZipFile

from import_phase5_evidence import ROOT, _preserve
from import_phase7_evidence import csv_rows, load, manifest, require
from spellcontext.contextual_benchmark import HeldOutSentence
from spellcontext.phase5_input import digest_file
from spellcontext.phase7_tuning import json_bytes
from spellcontext.phase8_input import verify_zip
from spellcontext.phase8_metrics import spelling_pairs
from spellcontext.phase8_run import BENCHMARK, CACHE, FREEZE, STATE, _make_benchmark

EVIDENCE = ROOT / "evidence/experiments/phase8"
READY = ROOT / "kaggle/ready/phase8"
ARCHIVE_HASHES = {
    "Results": "4e884dd9bc4f01fa925232c97fbd34208d3062774abc54c939660ffc998cd9bd",
    "Resume": "4f1451e271fcdb2b845d4623d057eb0af0d245e81cff47f09cc56a64831c3e5e",
}
EXPECTED = {
    "isolated": (5219, 2845, 1189, 1731, 1992, 2425, 878, 75, "1.572424955e-174"),
    "contextual": (1617, 1306, 845, 1082, 946, 1155, 185, 84, "6.867733630e-10"),
    "isolated_development_unseen_observed": (4725, 2487, 1158, 1656, 1872, 2223, 780, 66, "1.018121112e-155"),
}


def digest(value):
    return sha256(json_bytes(value)).hexdigest()


def verify_identity(release, input_manifest, evaluation, results, resume, result_manifest, resume_manifest):
    frozen = load(evaluation, "metadata/frozen_experiment.json")
    input_hashes = {name: record["sha256"] for name, record in input_manifest["files"].items()}
    hashes = {name: value for name, value in input_hashes.items() if name.startswith("test/")}
    permit = {"package_manifest_sha256": release["manifest_sha256"], "dataset_id": input_manifest["dataset_id"],
              "split": "test", "data_class": "frozen final test", "frozen": frozen, "test_split_sha256": hashes}
    key = digest(permit)
    require(load(results, STATE) == {**permit, "run_key": key} and result_manifest["run_key"] == resume_manifest["run_key"] == key,
            "archive provenance differs from the frozen Phase 8 package")
    require((frozen["alpha"], frozen["lambda"], frozen["seed"], frozen["max_distance"], frozen["include_original"]) == (.01, 1, 42, 2, False),
            "unexpected frozen model settings")
    require(all(frozen[field] == input_hashes[name] for field,name in (
        ("m1_sha256", "models/noisy_channel.json"), ("bigram_sha256", "models/bigram_v1.json"),
        ("protocol_sha256", "evaluation_protocol.md"), ("selection_sha256", "models/selected_m2.json"),
    )), "frozen model or protocol hashes disagree")
    require(resume_manifest["files"].keys() == {STATE, CACHE, FREEZE, BENCHMARK} and
            all(resume.read(name) == results.read(name) for name in (STATE, FREEZE, BENCHMARK)), "resume payload mismatch")
    checkpoint_id = {"run_key": key, "benchmark_sha256": result_manifest["files"][BENCHMARK]}
    require(load(results, FREEZE) == {"run_key": key, "sha256": checkpoint_id["benchmark_sha256"]}, "benchmark receipt mismatch")
    require(results.read("metadata/evaluation_protocol.md") == evaluation.read("evaluation_protocol.md") and
            results.read("metadata/validation_reference.json") == evaluation.read("metadata/validation_reference.json"),
            "protocol or historical reference payload differs")
    status = load(results, "logs/status.json")
    require(status["status"] == "complete" and status["run_key"] == key, "expected a complete final test run")
    return key, digest(checkpoint_id), checkpoint_id["benchmark_sha256"], status


def verify_predictions(evaluation, results, resume, fingerprint):
    pairs = spelling_pairs(evaluation.read("test/birkbeck.csv"))
    lines = evaluation.read("test/big.txt").decode().splitlines()
    sentence_rows = list(csv_rows(evaluation, "test/big_sentences.csv"))
    require([int(row["text_line"]) for row in sentence_rows] == list(range(1, len(lines)+1)), "unaligned final text IDs")
    sentences = [HeldOutSentence(row["sentence_id"], tuple(line.split())) for row, line in zip(sentence_rows, lines, strict=True)]
    require((len(pairs),len(sentences),sum(len(row.tokens) for row in sentences)) == (5219,8702,162114), "frozen count mismatch")
    benchmark = load(results, BENCHMARK)
    require(benchmark == _make_benchmark(sentences, pairs) and benchmark["construction"] == load(results, "benchmark/construction.json"),
            "contextual join or construction counts differ from the frozen seed-42 protocol")
    m1 = load(evaluation, "models/noisy_channel.json")["payload"]
    vocabulary = set(m1["unigram"]["vocabulary"])
    development = set(evaluation.read("metadata/development_observed_sha256.txt").decode().splitlines())
    targets = defaultdict(set)
    for pair in pairs:
        targets[pair.observed].add(pair.target)
    bench_targets = defaultdict(set)
    for row in benchmark["examples"]:
        bench_targets[row["observed"]].add(row["target"])
    with closing(sqlite3.connect(":memory:")) as database:
        database.deserialize(resume.read(CACHE))
        database.execute("PRAGMA trusted_schema=OFF")
        require(database.execute("PRAGMA quick_check").fetchone() == ("ok",), "resume database integrity failure")
        require(database.execute("SELECT fingerprint FROM identity").fetchall() == [(fingerprint,)], "checkpoint identity mismatch")
        checkpoint = dict(database.execute("SELECT observed,result FROM queries"))
    expected = {f"iso:{word}" for word in targets} | {f"ctx:{row['example_id']}" for row in benchmark["examples"]}
    require(checkpoint.keys() == expected, "checkpoint record inventory mismatch")
    state = load(results, "logs/checkpoint.json")
    require(state == {"fingerprint": fingerprint, "state": "complete", "queries": len(expected),
                      "isolated_unique_observations": len(targets), "contextual_examples": len(benchmark["examples"])},
            "checkpoint statistics mismatch")

    def top3(records):
        return [item["word"] for item in records if item["log_score"] is not None][:3]

    def shared(row, cached):
        retrieved = {item["word"] for item in cached["M1"]}
        gold, observed = row["target"], row["observed"]
        require(len(retrieved) == len(cached["M1"]) == row["candidate_count"] and observed not in retrieved
                and retrieved <= vocabulary and row["covered"] == (gold in retrieved) and row["oov"] == (gold not in vocabulary)
                and row["beyond"] == (row["edit_distance"] > 2) and row["observed_targets"] == sorted(targets[observed])
                and row["cold_ms"] == cached["latency_ms"] and row["rankings"]["M1"] == top3(cached["M1"]),
                f"prediction differs from checkpoint or vocabulary: {row['pair_id']}")
        return retrieved

    isolated = load(results, "predictions/isolated_test.json")
    for pair, row in zip(sorted(pairs, key=lambda item: item.pair_id), isolated, strict=True):
        require((row["pair_id"],row["observed"],row["target"]) == (pair.pair_id,pair.observed,pair.target), "isolated input mismatch")
        cached = json.loads(checkpoint[f"iso:{pair.observed}"])
        retrieved = shared(row, cached)
        require(retrieved == {item["word"] for item in cached["M0"]} and row["rankings"]["M0"] == top3(cached["M0"])
                and row["unseen_observed_in_development"] == (sha256(pair.observed.encode()).hexdigest() not in development),
                f"isolated candidate or sensitivity cohort mismatch: {pair.pair_id}")
    contextual = load(results, "predictions/contextual_test.json")
    for example,row in zip(benchmark["examples"], contextual, strict=True):
        require(all(row[key] == value for key,value in example.items()), "contextual prediction input mismatch")
        cached = json.loads(checkpoint[f"iso:{row['observed']}"])
        context = json.loads(checkpoint[f"ctx:{row['example_id']}"])
        retrieved = shared(row, cached)
        require(row["rankings"]["M2"] == context["top3"] and set(context["top3"]) <= retrieved and len(context["top3"]) <= 3
                and row["scores"] == context["score_components"] and row["m2_rerank_ms"] == context["rerank_ms"]
                and row["benchmark_targets"] == len(bench_targets[row["observed"]]), "context checkpoint prediction mismatch")
    return isolated, contextual, benchmark["construction"], len(expected)


def audit_cohort(name, rows, models, recorded, statistics):
    count = len(rows)
    n_covered = sum(row["covered"] for row in rows)
    require(recorded["pairs"] == count, f"{name} denominator mismatch")
    ranks = {(model,k): sum(row["target"] in row["rankings"][model][:k] for row in rows) for model in models for k in (1,3)}
    pairs = Counter((row["target"] in row["rankings"][models[0]][:1], row["target"] in row["rankings"][models[1]][:1])
                    for row in rows)
    labels = {(True, True):"both_correct", (True,False):"regressions", (False,True):"fixes", (False,False):"both_wrong"}
    table = {label: pairs[key] for key,label in labels.items()}
    fixes, regressions = table["fixes"], table["regressions"]
    discordant = fixes+regressions
    with localcontext() as context:
        context.prec = 40
        p_value = min(Decimal(1), Decimal(2*sum(comb(discordant,k) for k in range(min(fixes,regressions)+1))) / 2**discordant)
    formatted_p = format(p_value, ".10g")
    require((count,n_covered,*ranks.values(),fixes,regressions,formatted_p) == EXPECTED[name], f"{name} differs from submitted results")
    require(recorded["paired_top1"] == statistics["paired_top1"] == table and statistics["discordant"] == discordant
            and statistics["p_value_scientific"] == formatted_p and isclose(statistics["p_value"], float(p_value), rel_tol=1e-12),
            f"{name} paired statistics disagree")

    def verify_rate(metric, hits, denom):
        require(metric["count"] == hits and metric["denominator"] == denom and
                isclose(metric["percent"], 100*hits/denom, abs_tol=1e-12), f"{name} reported rate differs from saved predictions")

    for (model,k), hits in ranks.items():
        verify_rate(recorded["models"][model][f"top{k}"], hits, count)
        verify_rate(recorded["models"][model][f"top{k}_covered"], hits, n_covered)
    for metric, hits in {"coverage": n_covered, "out_of_vocabulary":sum(row["oov"] for row in rows),
                         "beyond_distance_2":sum(row["beyond"] for row in rows),
                         "beyond_and_oov":sum(row["beyond"] and row["oov"] for row in rows),
                         "empty_candidates":sum(row["candidate_count"] == 0 for row in rows),
                         "eligible_retrieval_failures":sum(not (row["oov"] or row["beyond"] or row["covered"]) for row in rows)}.items():
        verify_rate(recorded["diagnostics"][metric], hits, count)
    for k in (1,3):
        a,b = (ranks[model,k] for model in models)
        change = {"net_correct": b-a, "percentage_points":100*(b-a)/count, "relative_error_reduction_percent":100*(b-a)/(count-a)}
        require(recorded["change"][f"top{k}"] == statistics["change"][f"top{k}"] == change, f"{name} change statistics disagree")
    for field,key in (("target","repeated_targets"),("observed","repeated_observed_forms"),("sentence_id","repeated_source_sentences")):
        groups = Counter(row[field] for row in rows if field in row)
        require(statistics[key] == {"distinct":len(groups), "repeated_groups":sum(n > 1 for n in groups.values()),
                                    "examples_in_repeated_groups": sum(n for n in groups.values() if n > 1),
                                    "max_examples_per_group":max(groups.values(), default=0), "available": bool(groups)},
                f"{name} dependent unit counts disagree")
    return {"pairs":count,"covered":n_covered,"correct":{f"{model}_top{k}":hits for (model,k),hits in ranks.items()},
            "paired_top1":table,"exact_mcnemar_p":formatted_p,"change":recorded["change"]}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True, help="Local directory containing the Results and Resume archives")
    args = parser.parse_args()
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True, help="Local directory containing the Results and Resume archives")
    args = parser.parse_args()
    sources = {name: args.archive_dir / (f"SpellContext_Phase8_{name}.zip") for name in ARCHIVE_HASHES}
    for name, path in sources.items():
        require(digest_file(path) == ARCHIVE_HASHES[name], f"{name} does not match the submitted SHA256")
    release = json.loads((READY / "evaluation_checksums.json").read_bytes())
    package = READY / release["archive"]
    require(digest_file(package) == release["archive_sha256"], "frozen evaluation package SHA256 mismatch")
    approved = verify_zip(package, release["manifest_sha256"])
    with ZipFile(package) as evaluation, ZipFile(sources["Results"]) as results, ZipFile(sources["Resume"]) as resume:
        rm = manifest(results,"metadata/artifact_manifest.json","spellcontext.phase8.complete")
        bm = manifest(resume,"manifest.json","spellcontext.phase8.resume")
        key,fingerprint,benchmark_sha,status = verify_identity(release,approved,evaluation,results,resume,rm,bm)
        isolated,contextual,construction,queries = verify_predictions(evaluation,results,resume,fingerprint)
        require((status["test_pairs"],status["contextual_examples"]) == (len(isolated),len(contextual)), "run status counts mismatch")
        stats = load(results,"metrics/statistical_analysis.json")
        a = load(results,"metrics/isolated_test.json")
        b = load(results,"metrics/contextual_test.json")
        unseen = [row for row in isolated if row["unseen_observed_in_development"]]
        cohorts = [("isolated",isolated,("M0","M1"),a["primary"]), ("contextual",contextual,("M1","M2"),b["primary"]),
                   ("isolated_development_unseen_observed",unseen,("M0","M1"),a["development_unseen_observed"])]
        verified = {name:audit_cohort(name,rows,models,recorded,stats[name]) for name,rows,models,recorded in cohorts}
        by_pair = {"Isolated":{row["pair_id"]:row for row in isolated}, "Contextual":{row["pair_id"]:row for row in contextual}}
        for example in load(results,"report/error_analysis.json")["featured_failures"]:
            predictions = by_pair[example["experiment"]][example["pair_id"]]
            require(all(example[k] == v for k,v in predictions.items())
                    and any(example["target"] not in ranks[:1] for ranks in example["rankings"].values()), "featured failure is not traceable")
        for name in results.namelist():
            _preserve(EVIDENCE / name, results.read(name))
    for source in sources.values():
        _preserve(EVIDENCE / "archives" / source.name, source.read_bytes())
    receipt = {"run_key":key,"archive_sha256":ARCHIVE_HASHES,"package_manifest_sha256":release["manifest_sha256"],
               "m1_sha256":release["m1_sha256"],"bigram_sha256":release["bigram_sha256"],"benchmark_sha256":benchmark_sha,
               "checkpoint_fingerprint":fingerprint,"verified_checkpoint_queries":queries,"partition":"test",
               "test_split_sha256": release["origins"]["test_split_sha256"], "cohorts":verified,
               "benchmark_construction":{k:construction[k] for k in ("matched_pairs","unmatched_pairs","pair_exclusions","selected_targets")},
               "recorded_at_utc":status["recorded_at_utc"]}
    _preserve(EVIDENCE / "independent_verification.json", json_bytes(receipt))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
