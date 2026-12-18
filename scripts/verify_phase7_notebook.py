"""Validate delivery files and execute Phase 7 with invented fixtures only."""

from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from build_phase7_notebook import NOTEBOOK, SCRIPT, render
from build_phase7_package import DESTINATION, ROOT, build_package, verified_phase6
from spellcontext.error_model import ErrorModel
from spellcontext.model_artifact import save_model_artifact
from spellcontext.phase7_input import DEVELOPMENT_NAME, verify_zip
from spellcontext.phase7_run import BENCHMARK, BIGRAM, CACHE, OUTPUT_NAME, RESULTS_NAME, RESUME_NAME
from spellcontext.phase7_tuning import ALPHAS, WEIGHTS, json_bytes, select_best, write_archive
from spellcontext.unigram_model import UnigramLanguageModel


def fixture(phase6_entries, root):
    train = ["the cat walks", "the cat runs", "a dog walks", "the dog runs", "across the street",
             "ten acres of land", "the street", "a farm has ten acres of land", "i walked across the street"]
    validation = ["the cat walks home", "a dog runs outside", "we walked across the street", "ten acres lie fallow",
                  "the unicorn slept", "the street ends here", "some vacant land"]
    train_pairs = [("cat", "cta"), ("dog", "dgo"), ("street", "stret"), ("land", "lnad")]
    pairs = [("cat", "cet"), ("dog", "dgg"), ("across", "acress"), ("acres", "acress"), ("unicorn", "uncron"),
             ("street", "z"), ("land", "lnad"), ("cat", "cet"), ("missing", "mising")]
    entries = {name: body for name, body in phase6_entries.items()
               if name.startswith("shared/")}
    for split, sentences, spelling in (("train", train, train_pairs), ("validation", validation, pairs)):
        entries[f"{split}/big.txt"] = ("\n".join(sentences) + "\n").encode()
        entries[f"{split}/big_sentences.csv"] = ("sentence_id,text_line\n" + "".join(
            f"{split}-s{i},{i}\n" for i, _ in enumerate(sentences, 1))).encode()
        entries[f"{split}/birkbeck.csv"] = ("pair_id,correct_normalized,misspelling_normalized\n" + "".join(
            f"{split}-p{i},{target},{observed}\n" for i, (target, observed) in enumerate(spelling, 1))).encode()
    model = root / "fixture_m1.json"
    receipt = save_model_artifact(model, UnigramLanguageModel.fit(" ".join(train).split()),
                                  ErrorModel.fit(train_pairs), {"fixture": True})
    entries["baseline/noisy_channel.json"] = model.read_bytes()
    entries["baseline/model_checksums.json"] = json_bytes({**receipt, "run_key": "synthetic-phase5"})
    entries["dataset_metadata.json"] = json_bytes({"dataset_id": "spellcontext-phase7-fixture"})
    entries["manifest.json"] = json_bytes({
        "schema_version": 1, "package_kind": "spellcontext.phase6.development", "fit_split": "train", "selection_split": "validation",
        "seed": 42, "baseline_model_sha256": receipt["sha256"], "phase5_run_key": "synthetic-phase5",
        "dataset_id": "spellcontext-phase7-fixture", "files": {name: {"bytes": len(body), "sha256": sha256(body).hexdigest()}
                                                              for name, body in entries.items()},
    })
    verification = {"model_sha256": receipt["sha256"], "run_key": "synthetic-phase5", "partition": "validation",
                    "primary": {"fixture": True}}
    config = json.loads((ROOT / "kaggle/configs/phase7.json").read_bytes())
    config.update(expected_train_sentences=len(train), expected_train_tokens=sum(len(line.split()) for line in train),
                  preflight_examples=4, runtime_budget_seconds=180)
    return entries, verification, config


def check_archive(path, manifest_name, kind):
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read(manifest_name))
        assert manifest["kind"] == kind and set(archive.namelist()) == manifest["files"].keys() | {manifest_name}
        for name, checksum in manifest["files"].items():
            assert sha256(archive.read(name)).hexdigest() == checksum
    return manifest


def inspect_output(work):
    from PIL import Image

    output = work / OUTPUT_NAME
    read = lambda name: json.loads((output / name).read_bytes())
    grid = read("metrics/tuning_results.json")
    baseline = read("metrics/contextual_m1.json")
    best = read("models/best_config.json")
    assert len(grid) == 15 and {(run["alpha"], run["lambda"]) for run in grid} == {
        (alpha, weight) for alpha in ALPHAS for weight in WEIGHTS}
    assert best["experiment_id"] == select_best(reversed(grid))["experiment_id"]
    for row in (item for item in grid if item["lambda"] == 0):
        assert row["reused_m1_predictions"] and row["top1_correct"] == baseline["top1_correct"]
        assert row["top3_correct"] == baseline["top3_correct"] and row["fixes"] == row["regressions"] == 0
    examples = read(BENCHMARK)["examples"]
    assert len(examples) == 7 and len({row["example_id"] for row in examples}) == 7
    assert len({row["sentence_id"] for row in examples}) == 7 and all(run["examples"] == 7 for run in grid)
    training = read("metadata/bigram_training.json")
    assert training["sentences"] == 9 and training["bigram_occurrences"] == training["normalized_tokens"] + 9
    assert all(item["max_abs_error"] < 1e-10 for item in training["normalization"].values())
    report = read("report/error_analysis.json")
    assert report["acress"]["count"] == 2 and report["candidate_unavailable"]["count"] >= 2
    audit = read("benchmark/statistics.json")
    assert audit["duplicate_exclusions"]["pairs"] == 1 and audit["oov"] == audit["beyond_distance_2"] == 1
    assert len(read("report/acress_probes.json")["examples"]) == 2
    figures = list((output / "charts").iterdir())
    assert len(figures) == 20
    for file in (figure for figure in figures if figure.suffix == ".png"):
        with Image.open(file) as image:
            assert abs(image.info["dpi"][0] - 300) < .01
            image.verify()
    check_archive(work / RESULTS_NAME, "metadata/artifact_manifest.json", "spellcontext.phase7.complete")
    check_archive(work / RESUME_NAME, "manifest.json", "spellcontext.phase7.resume")
    deterministic = [{key: value for key, value in row.items() if key != "seconds"} for row in grid]
    return deterministic, (output / BIGRAM).read_bytes(), (output / BENCHMARK).read_bytes()


def sync_script(root, pin, inputs, work):
    _, script = render(pin, input_root=inputs, working_root=work, synthetic=True)
    file = root / f"{work.name}.py"
    file.write_text(script, encoding="utf-8")
    return subprocess.run([sys.executable, "-B", str(file)], cwd=root, encoding="utf-8", capture_output=True,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=180)


def main():
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    import nbformat
    from nbclient import NotebookClient

    phase6_entries, _ = verified_phase6()
    receipt = json.loads((DESTINATION.parent / "development_checksums.json").read_bytes())
    manifest = verify_zip(DESTINATION, receipt["manifest_sha256"])
    assert not manifest["synthetic_fixture"] and sha256(DESTINATION.read_bytes()).hexdigest() == receipt["sha256"]
    delivered = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(delivered)
    expected, script = render(receipt["manifest_sha256"])
    assert delivered == nbformat.from_dict(expected) and SCRIPT.read_text(encoding="utf-8") == script
    assert all(cell.execution_count is None and not cell.outputs for cell in delivered.cells if cell.cell_type == "code")
    compile(script, str(SCRIPT), "exec")
    print("Production delivery: nbformat, synchronized syntax, approved data and package hashes verified.")
    with TemporaryDirectory(prefix="spellcontext-phase7-fixture-") as temporary:
        root = Path(temporary)
        contents, verification, config = fixture(phase6_entries, root)
        inputs, work = root / "inputs", root / "work"
        archive_path = inputs / "owner/dataset" / DEVELOPMENT_NAME
        built = build_package(archive_path, contents, verification, config, synthetic=True)
        pin = built["manifest_sha256"]
        notebook, _ = render(pin, input_root=inputs, working_root=work, synthetic=True)
        test_notebook = nbformat.from_dict(notebook)
        kernel = root / "kernels/python3"
        kernel.mkdir(parents=True)
        (kernel / "kernel.json").write_bytes(json_bytes({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python 3 synthetic", "language": "python",
        }))
        manager = KernelManager(kernel_name="python3", kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel.parent)]))
        NotebookClient(test_notebook, km=manager, timeout=180, resources={"metadata": {"path": str(root)}}).execute(
            cleanup_kc=True, env={**os.environ, "IPYTHONDIR": str(root / "ipython"), "JUPYTER_RUNTIME_DIR": str(root / "jupyter")},
        )
        assert [cell.execution_count for cell in test_notebook.cells if cell.cell_type == "code"] == [1, 2, 3, 4]
        initial = inspect_output(work)
        print("Synthetic Jupyter Run All: 4/4 code cells, 7 examples, 15 configurations, 20 verified figure files.")

        extracted_root = root / "extracted"
        dataset = extracted_root / "mount/owner/arbitrary"
        dataset.mkdir(parents=True)
        verify_zip(archive_path, pin, synthetic=True, extract_to=dataset)
        with ZipFile(work / RESUME_NAME) as archive:
            entries = {item: archive.read(item) for item in archive.namelist()}
        cached = root / "interrupted.sqlite3"
        cached.write_bytes(entries[CACHE])
        with closing(sqlite3.connect(cached)) as db, db:
            removed = db.execute("SELECT observed FROM queries WHERE observed LIKE 'ctx:%' ORDER BY observed DESC LIMIT 1").fetchone()[0]
            assert db.execute("DELETE FROM queries WHERE observed = ?", (removed,)).rowcount == 1
        entries[CACHE] = cached.read_bytes()
        portable = json.loads(entries["manifest.json"])
        portable["files"][CACHE] = sha256(entries[CACHE]).hexdigest()
        entries["manifest.json"] = json_bytes(portable)
        write_archive(extracted_root / RESUME_NAME, entries)
        resumed_work = root / "resumed_work"
        resumed = sync_script(root, pin, extracted_root, resumed_work)
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        assert "Restored verified checkpoint" in resumed.stdout and initial == inspect_output(resumed_work)
        with closing(sqlite3.connect(resumed_work / OUTPUT_NAME / CACHE)) as db:
            assert db.execute("SELECT count(*) FROM queries WHERE observed=?", (removed,)).fetchone() == (1,)
        print("Synthetic synced script: extracted mount and portable resume restored one missing context; frozen artifacts and all metrics reproduced.")

        portable["run_key"] = "incompatible"
        entries["manifest.json"] = json_bytes(portable)
        write_archive(extracted_root / RESUME_NAME, entries)
        rejected = sync_script(root, pin, extracted_root, root / "rejected_work")
        assert rejected.returncode and "incompatible Phase 7 resume archive" in rejected.stderr
        budget_inputs = root / "budget_inputs"
        budget_pin = build_package(budget_inputs / DEVELOPMENT_NAME, contents, verification,
                                   {**config, "runtime_budget_seconds": 1e-12}, synthetic=True)["manifest_sha256"]
        limited_work = root / "limited_work"
        limited = sync_script(root, budget_pin, budget_inputs, limited_work)
        assert limited.returncode == 0, limited.stdout + limited.stderr
        assert "INCOMPLETE" in limited.stdout and not (limited_work / RESULTS_NAME).exists()
        check_archive(limited_work / RESUME_NAME, "manifest.json", "spellcontext.phase7.resume")
        print("Synthetic failure modes: incompatible resume rejected; exhausted budget returned only a verified resume ZIP.")


if __name__ == "__main__":
    main()
