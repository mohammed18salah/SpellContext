"""Validate the delivered notebook and execute the workflow with synthetic inputs only."""

import argparse
from contextlib import closing
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from build_phase5_notebook import NOTEBOOK, SCRIPT, render
from build_phase5_package import DEVELOPMENT_NAME, READY, ROOT, build_package, json_bytes, verify_development_zip
from spellcontext.phase5_input import RESUME_FILES, checked_zip_members, find_development
from spellcontext.phase5_reporting import _archive


def make_fixture(root):
    """Create small, explicitly synthetic files with the production schema."""
    data = {
        "train": (
            ["a a bb hello hello cat cat dress", "bb held help", "recipe receive", "across actress"],
            [("abb", "ab"), ("abb", "abbx"), ("train", "trian"), ("needle", "nedle"),
             ("queen", "quen"), ("needle", "x"), ("jello", "hell")],
        ),
        "validation": (
            ["these sentences never fit the model", "unicorn appears here only"],
            [("bb", "b"), ("a", "b"), ("cat", "cta"), ("xylophone", "b"), ("hello", "helo"),
             ("dress", "drss"), ("beta", "zzzzzzzzzzzz"), ("bb", "ab"), ("unicorn", "unicrn")],
        ),
    }
    digests = {}
    split_counts = {}
    error_counts = {}
    for split, (sentences, pairs) in data.items():
        relative = f"data/splits/{split}"
        directory = root / relative
        directory.mkdir(parents=True)
        split_counts[split] = {"sentences": len(sentences), "tokens": sum(len(line.split()) for line in sentences)}
        error_counts[split] = {"pairs": len(pairs)}
        (directory / "big.txt").write_text("\n".join(sentences) + "\n", encoding="utf-8")
        with (directory / "big_sentences.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sentence_id", "text_line", "start_char", "end_char", "tokens", "normalized_sha256"])
            offset = 0
            for number, line in enumerate(sentences, 1):
                writer.writerow([f"{split}-s{number}", number, offset, offset + len(line), len(line.split()),
                                 sha256(line.encode()).hexdigest()])
                offset += len(line) + 1
        with (directory / "birkbeck.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["pair_id", "correct_normalized", "misspelling_normalized"])
            writer.writerows((f"{split}-p{n:02d}", target, observed)
                             for n, (target, observed) in enumerate(pairs, 1))
        for path in directory.iterdir():
            digests[f"{relative}/{path.name}"] = sha256(path.read_bytes()).hexdigest()
    stats = root / "data/processed/dataset_stats.json"
    stats.parent.mkdir()
    stats.write_bytes(json_bytes({
        "dataset_id": "spellcontext-phase5-synthetic", "seed": 42, "sources": [],
        "big_txt": {"split_counts": split_counts}, "birkbeck": {"counts": error_counts},
        "data_artifacts_sha256": digests,
    }))


def _verify_result(working):
    output = working / "SpellContext_Phase5"
    metrics = json.loads((output / "metrics/validation_metrics.json").read_text(encoding="utf-8"))
    assert metrics["data_class"] == "synthetic" and metrics["primary"]["pairs"] == 9
    assert metrics["unseen_observed_in_train"]["pairs"] == 8
    with (output / "predictions/validation_predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len({row["pair_id"] for row in rows}) == len(rows) == 9
    assert any(row["candidate_count"] == "0" for row in rows)
    assert any(row["target_in_vocabulary"] == "False" for row in rows)
    training = json.loads((output / "metadata/training_statistics.json").read_text(encoding="utf-8"))
    assert training["unigram"]["token_count"] == 15 and training["error_channel"]["input_pairs"] == 7
    assert training["error_channel"]["beyond_radius"] >= 1
    from PIL import Image

    files = list((output / "charts").iterdir())
    assert len(files) == 22
    for image in (path for path in files if path.suffix == ".png"):
        with Image.open(image) as actual:
            assert abs(actual.info["dpi"][0] - 300) < .01
            actual.verify()
    with ZipFile(working / "SpellContext_Phase5_Results.zip") as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read("metadata/artifact_manifest.json"))
        assert manifest["kind"] == "spellcontext.phase5.complete"
        assert all(sha256(archive.read(name)).hexdigest() == value for name, value in manifest["files"].items())
    return rows, metrics


def main():
    import nbformat
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path, help="Optional directory for inspecting synthetic chart PNGs")
    args = parser.parse_args()
    checksum = json.loads((READY / "development_checksums.json").read_text(encoding="utf-8"))
    approved = READY / DEVELOPMENT_NAME
    assert sha256(approved.read_bytes()).hexdigest() == checksum["archive_sha256"]
    manifest = verify_development_zip(approved, checksum["manifest_sha256"])
    delivered = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(delivered)
    expected, synced = render(checksum["manifest_sha256"])
    assert delivered == nbformat.from_dict(expected) and SCRIPT.read_text(encoding="utf-8") == synced
    assert all(cell.execution_count is None and cell.outputs == [] for cell in delivered.cells if cell.cell_type == "code")
    print(f"Production notebook: nbformat valid, 14 ordered unexecuted code cells, synced script syntax valid.")
    print(f"Development ZIP: {checksum['bytes']:,} bytes, {checksum['files']} files, all hashes verified, no test files.")
    assert manifest["data_class"] == "frozen"

    with TemporaryDirectory(prefix="spellcontext-phase5-synthetic-") as temporary:
        root = Path(temporary)
        fixture = root / "fixture"
        make_fixture(fixture)
        inputs = root / "inputs/owner/mount"
        inputs.mkdir(parents=True)
        zipped = inputs / "uploaded-fixture.zip"
        built = build_package(zipped, fixture, synthetic=True, options={
            "preflight_queries": 3, "snapshot_interval_queries": 2, "validation_budget_seconds": 360,
        })
        work = root / "work"
        notebook, _ = render(built["manifest_sha256"], input_root=root / "inputs", working_root=work, synthetic=True)
        synthetic = nbformat.from_dict(notebook)
        nbformat.validate(synthetic)
        kernel_path = root / "kernels/python3"
        kernel_path.mkdir(parents=True)
        (kernel_path / "kernel.json").write_bytes(json_bytes({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python 3 synthetic", "language": "python",
        }))
        manager = KernelManager(kernel_name="python3",
                                kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(root / "kernels")]))
        environment = {**os.environ, "IPYTHONDIR": str(root / "ipython"), "JUPYTER_RUNTIME_DIR": str(root / "jupyter")}
        NotebookClient(synthetic, km=manager, timeout=180, resources={"metadata": {"path": str(root)}}).execute(
            cleanup_kc=True, env=environment,
        )
        assert [cell.execution_count for cell in synthetic.cells if cell.cell_type == "code"] == list(range(1, 15))
        rows, metrics = _verify_result(work)
        print("Synthetic Jupyter Run All: 14/14 code cells; 9 validation rows; 11 PNG/SVG figures at the requested DPI.")
        if args.preview_dir is not None:
            args.preview_dir.mkdir(parents=True, exist_ok=True)
            for name in ("word_frequency", "validation_top1", "validation_coverage", "character_confusion"):
                copyfile(work / "SpellContext_Phase5/charts" / f"{name}.png",
                         args.preview_dir / f"phase5_synthetic_{name}.png")

        extracted = root / "resume_inputs/arbitrary/extracted"
        extracted.mkdir(parents=True)
        verify_development_zip(zipped, built["manifest_sha256"], synthetic=True, extract_to=extracted)
        staged = root / "synthetic-interruption"
        with ZipFile(work / "SpellContext_Phase5_Resume.zip") as archive:
            checked_zip_members(archive, RESUME_FILES | {"manifest.json"})
            run_key = json.loads(archive.read("manifest.json"))["run_key"]
            for name in RESUME_FILES:
                file = staged / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(archive.read(name))
        with closing(sqlite3.connect(staged / "predictions/validation_checkpoint.sqlite3")) as connection, connection:
            assert connection.execute("DELETE FROM queries WHERE observed = ?", ("cta",)).rowcount == 1
        _archive(staged, root / "resume_inputs/SpellContext_Phase5_Resume.zip",
                 RESUME_FILES, "manifest.json", "spellcontext.phase5.resume", run_key)
        resume_work = root / "resume_work"
        _, resume_script = render(built["manifest_sha256"], input_root=root / "resume_inputs",
                                  working_root=resume_work, synthetic=True)
        script = root / "resume.py"
        script.write_text(resume_script, encoding="utf-8")
        resumed = subprocess.run([sys.executable, "-B", str(script)], cwd=root, check=True,
                                 capture_output=True, text=True, encoding="utf-8",
                                 env={**environment, "PYTHONIOENCODING": "utf-8"}, timeout=180)
        assert "cached_unique_observed" in resumed.stdout
        resumed_rows, resumed_metrics = _verify_result(resume_work)
        for initial, replayed in zip(rows, resumed_rows, strict=True):
            if initial["observed"] == "cta":
                initial.pop("cold_inference_ms")
                replayed.pop("cold_inference_ms")
            assert initial == replayed
        for cohort in ("primary", "unseen_observed_in_train"):
            metrics[cohort].pop("latency_unique_observed")
            resumed_metrics[cohort].pop("latency_unique_observed")
        assert metrics == resumed_metrics
        print("Synthetic synced script: extracted mount, fresh-directory resume, one missing observation scored, metrics reproduced.")

        extra = root / "resume_inputs/test"
        extra.mkdir()
        (extra / "test.csv").write_text("synthetic sentinel, never read", encoding="utf-8")
        try:
            find_development(root / "resume_inputs", resume_work, built["manifest_sha256"], synthetic=True)
        except ValueError as error:
            assert "extra or missing files" in str(error)
        else:
            raise AssertionError("an attached test-like file should fail discovery")
        print("Synthetic attachment check: extra test-like attachment rejected.")
    print("No real training, real validation or final test evaluation was executed.")


if __name__ == "__main__":
    main()
