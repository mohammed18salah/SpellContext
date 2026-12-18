"""Build and validate private-use Kaggle inputs from an explicit file list."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .data_sources import sha256_file, write_json
from .prepare import STATS_FILE

SPLIT_FILES = ("big.txt", "big_sentences.csv", "birkbeck.csv")
SHARED_FILES = (
    "requirements.txt",
    "kaggle/configs/phase2.json",
    "kaggle/configs/phase4.json",
    "scripts/train_noisy_channel.py",
    "src/edit_distance.py",
    "src/candidate_generator.py",
    "src/spellcontext/__init__.py",
    "src/spellcontext/edit_distance.py",
    "src/spellcontext/candidate_generator.py",
    "src/spellcontext/candidate_evaluation.py",
    "src/spellcontext/_probability.py",
    "src/spellcontext/unigram_model.py",
    "src/spellcontext/error_model.py",
    "src/spellcontext/edit_alignment.py",
    "src/spellcontext/noisy_channel.py",
    "src/spellcontext/model_artifact.py",
    "src/spellcontext/training.py",
    "src/spellcontext/data_sources.py",
    "src/spellcontext/datasets.py",
    "src/spellcontext/dataset_report.py",
    "src/spellcontext/prepare.py",
)


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _verified_split(root: Path, split: str, stats: dict) -> dict[str, bytes]:
    entries = {}
    for name in SPLIT_FILES:
        relative = f"data/splits/{split}/{name}"
        data = (root / relative).read_bytes()
        if sha256(data).hexdigest() != stats["data_artifacts_sha256"].get(relative):
            raise ValueError(f"{relative} does not match the prepared dataset manifest")
        entries[f"{split}/{name}"] = data
    return entries


def _write_archive(path: Path, entries: dict[str, bytes], metadata: dict) -> dict:
    manifest = {**metadata, "files": {
        name: {"bytes": len(data), "sha256": sha256(data).hexdigest()} for name, data in entries.items()
    }}
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted({**entries, "manifest.json": _json_bytes(manifest)}.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted([*entries, "manifest.json"]) or archive.testzip() is not None:
            raise ValueError(f"archive failed entry list or CRC verification: {path.name}")
        on_disk_manifest = json.loads(archive.read("manifest.json"))
        if on_disk_manifest != manifest:
            raise ValueError(f"manifest failed verification: {path.name}")
        for name, file in manifest["files"].items():
            data = archive.read(name)
            if len(data) != file["bytes"] or sha256(data).hexdigest() != file["sha256"]:
                raise ValueError(f"archive entry failed integrity verification: {name}")
    return {"archive": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "files": len(entries) + 1}


def build_package(root: Path, destination: Path) -> dict:
    stats = json.loads((root / STATS_FILE).read_text(encoding="utf-8"))
    common = {
        "dataset_id": stats["dataset_id"], "dataset_protocol": stats["protocol"], "seed": stats["seed"],
        "source_sha256": {source["filename"]: source["sha256"] for source in stats["sources"]},
    }
    config = json.loads((root / "kaggle/configs/phase2.json").read_text(encoding="utf-8"))
    if config["seed"] != stats["seed"] or config["dataset_protocol"] != stats["protocol"]:
        raise ValueError("Kaggle configuration and prepared dataset use different protocols or seeds")
    development = {
        **_verified_split(root, "train", stats),
        **_verified_split(root, "validation", stats),
        **{f"shared/{name}": (root / name).read_bytes() for name in SHARED_FILES},
    }
    evaluation = _verified_split(root, "test", stats)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".spellcontext-export-", dir=destination) as temporary:
        staged = Path(temporary)
        packages = {
            "development": _write_archive(staged / "spellcontext-development.zip", development,
                                          {**common, "purpose": "train_and_validate"}),
            "evaluation": _write_archive(staged / "spellcontext-evaluation.zip", evaluation,
                                         {**common, "purpose": "final_test_only"}),
        }
        export = {**common, "packages": packages}
        write_json(staged / "export_manifest.json", export)
        for filename in [*(item["archive"] for item in packages.values()), "export_manifest.json"]:
            (staged / filename).replace(destination / filename)
    return export
