"""Check release integrity, then run only a synthetic final-evaluation fixture."""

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

from build_phase8_notebook import NOTEBOOK, SCRIPT, render
from build_phase8_package import DESTINATION, build
from verify_phase7_notebook import check_archive, fixture
from spellcontext.bigram_model import BigramLanguageModel
from spellcontext.model_artifact import load_model_artifact
from spellcontext.phase5_input import digest_file
from spellcontext.phase7_tuning import json_bytes, write_archive
from spellcontext.phase8_input import PACKAGE, verify_zip
from spellcontext.phase8_metrics import exact_mcnemar
from spellcontext.phase8_run import BENCHMARK, CACHE, OUTPUT, RESULTS, RESUME


def make_fixture(root):
    shared = {"shared/dummy": b""}
    contents, _, config = fixture(shared, root)
    prior, _, _ = load_model_artifact(root / "fixture_m1.json")
    train_text = contents["train/big.txt"].decode().splitlines()
    model = BigramLanguageModel.fit((line.split() for line in train_text), prior.vocabulary, alpha=.01)
    payload = model.to_dict()
    bigram = json_bytes({"kind": "spellcontext.bigram", "schema_version": 1, "run_key": "synthetic-phase7",
                         "payload": payload, "payload_sha256": sha256(json_bytes(payload)).hexdigest()})
    m1 = contents["baseline/noisy_channel.json"]
    selection = {"alpha": .01, "lambda": 1, "selection_split": "validation", "run_key": "synthetic-phase7",
                 "m1_sha256": sha256(m1).hexdigest(), "bigram_sha256": sha256(bigram).hexdigest()}
    test = {name.replace("validation/", "test/", 1): body for name,body in contents.items() if name.startswith("validation/")}
    counts = {"pairs": len(test["test/birkbeck.csv"].decode().splitlines())-1,
              "sentences": len(test["test/big.txt"].decode().splitlines()),
              "tokens": len(test["test/big.txt"].decode().split())}
    validation = {"isolated": {"pairs": 12, "M0_top1": 2, "M0_top3": 4, "M1_top1": 4, "M1_top3": 6},
                  "contextual": {"examples": 8, "M1_top1": 3, "M1_top3": 4, "M2_top1": 4, "M2_top3": 6}}
    origins = {"dataset_id": "synthetic-phase8", "test_split_sha256": {name: sha256(body).hexdigest() for name,body in test.items()}}
    return test, m1, bigram, selection, [contents["train/birkbeck.csv"]], validation, origins, counts


def inspect(work):
    from PIL import Image

    output = work / OUTPUT
    def read(name):
        return json.loads((output / name).read_bytes())

    isolated, contextual = (read(f"predictions/{name}_test.json") for name in ("isolated", "contextual"))
    metrics_a, metrics_b = (read(f"metrics/{name}_test.json") for name in ("isolated", "contextual"))
    stats = read("metrics/statistical_analysis.json")
    assert len(isolated) == 9 and len(contextual) == 7
    subset = metrics_a["development_unseen_observed"]
    assert subset["pairs"] == sum(row["unseen_observed_in_development"] for row in isolated) < len(isolated)
    assert read("benchmark/construction.json")["pair_exclusions"]["duplicate_pair"] == 1
    assert read("metadata/run_identity.json")["data_class"] == "synthetic fixture"
    for label, body, records, models in (("isolated",metrics_a,isolated,("M0","M1")),
                                        ("contextual",metrics_b,contextual,("M1","M2"))):
        cohort = body["primary"]
        assert cohort["diagnostics"]["coverage"]["count"] == sum(r["covered"] for r in records)
        for kind in models:
            for k in (1, 3):
                result = cohort["models"][kind][f"top{k}"]
                assert result["denominator"] == len(records)
                assert result["count"] == sum(r["target"] in r["rankings"][kind][:k] for r in records)
        table = stats[label]["paired_top1"]
        assert sum(table.values()) == len(records)
        assert stats[label]["p_value"] == exact_mcnemar(table["fixes"], table["regressions"])
    assert len(read("report/error_analysis.json")["featured_failures"]) >= 3
    chart_files = list((output / "charts").iterdir())
    assert len(chart_files) == 20
    for chart in (path for path in chart_files if path.suffix == ".png"):
        with Image.open(chart) as image:
            assert abs(image.info["dpi"][0]-300) < .01
            image.verify()
    check_archive(work / RESULTS, "metadata/artifact_manifest.json", "spellcontext.phase8.complete")
    check_archive(work / RESUME, "manifest.json", "spellcontext.phase8.resume")
    for row in isolated + contextual:
        row.pop("cold_ms")
        row.pop("m2_rerank_ms",None)
    return isolated, contextual, (output / BENCHMARK).read_bytes(), stats


def run_script(tmp, pin, inputs, work):
    _, code = render(pin, inputs, work, synthetic=True)
    file = tmp / f"{work.name}.py"
    file.write_text(code, encoding="utf-8")
    return subprocess.run([sys.executable,"-B", str(file)], cwd=tmp, capture_output=True, encoding="utf-8", timeout=180,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def main():
    import nbformat
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    release = json.loads((DESTINATION.parent / "evaluation_checksums.json").read_bytes())
    pin = release["manifest_sha256"]
    manifest = verify_zip(DESTINATION, pin)
    assert digest_file(DESTINATION) == release["archive_sha256"] and manifest["synthetic"] is False
    assert {name for name in manifest["files"] if name.startswith("test/")} == {"test/big.txt", "test/big_sentences.csv", "test/birkbeck.csv"}
    assert not any(name.startswith(("train/", "validation/")) for name in manifest["files"])
    built, script = render(pin)
    actual = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(actual)
    assert nbformat.from_dict(built) == actual and SCRIPT.read_text(encoding="utf-8") == script
    assert all(cell.execution_count is None and not cell.outputs for cell in actual.cells if cell.cell_type == "code")
    compile(script, str(SCRIPT), "exec")
    print("Production package SHA256, final split membership, nbformat, synchronized Python syntax and Kaggle POSIX paths verified.")
    with TemporaryDirectory(prefix="spellcontext-phase8-fixture-") as folder:
        root = Path(folder)
        args = make_fixture(root)
        inputs = root / "inputs"
        zipped = inputs / "mount/team" / PACKAGE
        receipt = build(zipped, *args, synthetic=True, budget=180)
        pin = receipt["manifest_sha256"]
        work = root / "jupyter_work"
        doc = nbformat.from_dict(render(pin, inputs, work, synthetic=True)[0])
        kernels = root / "kernels/python3"
        kernels.mkdir(parents=True)
        (kernels / "kernel.json").write_bytes(json_bytes({"argv": [sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
                                                        "display_name": "Synthetic Python", "language": "python"}))
        manager = KernelManager(kernel_name="python3", kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels.parent)]))
        NotebookClient(doc, km=manager, timeout=180, resources={"metadata": {"path": str(root)}}).execute(
            cleanup_kc=True, env={**os.environ, "IPYTHONDIR": str(root / "ipython"), "JUPYTER_RUNTIME_DIR": str(root / "jupyter")})
        assert [cell.execution_count for cell in doc.cells if cell.cell_type == "code"] == [1,2,3,4]
        initial = inspect(work)
        print("Synthetic Run All: 4/4 cells, 9 isolated and 7 contextual predictions, exact statistics, 20 validated figure files.")

        extracted = root / "extracted"
        mounted = extracted / "mount/fixture"
        mounted.mkdir(parents=True)
        verify_zip(zipped, pin, synthetic=True, target=mounted)
        with ZipFile(work / RESUME) as backup:
            contents = {name: backup.read(name) for name in backup.namelist()}
        damaged = root / "staged.sqlite3"
        damaged.write_bytes(contents[CACHE])
        with closing(sqlite3.connect(damaged)) as db, db:
            key = db.execute("SELECT observed FROM queries WHERE observed LIKE 'ctx:%' ORDER BY observed DESC LIMIT 1").fetchone()[0]
            assert db.execute("DELETE FROM queries WHERE observed=?", (key,)).rowcount == 1
        contents[CACHE] = damaged.read_bytes()
        resume = json.loads(contents["manifest.json"])
        resume["files"][CACHE] = sha256(contents[CACHE]).hexdigest()
        contents["manifest.json"] = json_bytes(resume)
        write_archive(extracted / RESUME, contents)
        redo = root / "resumed_work"
        replay = run_script(root, pin, extracted, redo)
        assert replay.returncode == 0, replay.stdout+replay.stderr
        assert "Restored compatible" in replay.stdout and inspect(redo) == initial
        original_sha = digest_file(redo / RESULTS)
        again = run_script(root, pin, extracted, redo)
        assert again.returncode == 0, again.stdout+again.stderr
        assert "Reusing verified complete" in again.stdout and original_sha == digest_file(redo / RESULTS)
        print("Synthetic extracted layout: resumed a missing SQLite context and reproduced predictions and statistics.")

        resume["run_key"] = "incompatible"
        contents["manifest.json"] = json_bytes(resume)
        write_archive(extracted / RESUME, contents)
        rejected = run_script(root, pin, extracted, root / "rejected")
        assert rejected.returncode and "incompatible final evaluation resume archive" in rejected.stderr
        tiny = root / "tiny_input"
        tiny_pin = build(tiny / PACKAGE, *args, synthetic=True, budget=1e-12)["manifest_sha256"]
        short = root / "short"
        limited = run_script(root, tiny_pin, tiny, short)
        assert limited.returncode == 0, limited.stdout+limited.stderr
        assert "incomplete" in limited.stdout and not (short / RESULTS).exists()
        check_archive(short / RESUME, "manifest.json", "spellcontext.phase8.resume")
        print("Synthetic interruption checks: incompatible resume rejected and exhausted budget published a verified resume only.")


if __name__ == "__main__":
    main()
