"""Build the notebook's pinned development-only ZIP from frozen split bytes."""

import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spellcontext.phase5_input import (
    DEVELOPMENT_FILES, DEVELOPMENT_NAME, PACKAGE_KIND, SPLITS, SPLIT_FILES, digest_file, sha256,
    verify_development_zip,
)

READY = ROOT / "kaggle/ready"
FROZEN_ID = "spellcontext-phase2-v1-dee2585b8252"
FROZEN_COUNTS = {
    "train": {"sentences": 40608, "tokens": 765773, "pairs": 24305},
    "validation": {"sentences": 8702, "tokens": 164148, "pairs": 5266},
}


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def build_package(destination, data_root=ROOT, *, synthetic=False, options=None):
    stats = json.loads((data_root / "data/processed/dataset_stats.json").read_text(encoding="utf-8"))
    dataset_id = stats["dataset_id"]
    counts = {split: {**stats["big_txt"]["split_counts"][split],
                     "pairs": stats["birkbeck"]["counts"][split]["pairs"]} for split in SPLITS}
    if not synthetic and (dataset_id != FROZEN_ID or counts != FROZEN_COUNTS or stats["seed"] != 42):
        raise ValueError("frozen dataset metadata does not match the Phase 5 protocol")
    upstream = {item["filename"]: item["sha256"] for item in stats["sources"]}
    inputs = {}
    for split in SPLITS:
        for filename in SPLIT_FILES:
            name = f"{split}/{filename}"
            relative = f"data/splits/{name}"
            body = (data_root / relative).read_bytes()
            if sha256(body).hexdigest() != stats["data_artifacts_sha256"].get(relative):
                raise ValueError(f"frozen split checksum mismatch: {relative}")
            inputs[name] = body
    phase4 = json.loads((ROOT / "kaggle/configs/phase4.json").read_text(encoding="utf-8"))
    phase4["dataset_id"] = dataset_id
    runtime = json.loads((ROOT / "kaggle/configs/phase5.json").read_text(encoding="utf-8"))
    if options is not None:
        runtime.update(options)
    inputs.update({
        "dataset_metadata.json": json_bytes({"dataset_id": dataset_id, "seed": stats["seed"], "splits": counts,
                                             "upstream_source_sha256": upstream}),
        "shared/requirements.txt": b"# Kaggle runtime: Python >= 3.11. Use the installed CPU environment.\nmatplotlib>=3.6\n",
        "shared/kaggle/configs/phase4.json": json_bytes(phase4),
        "shared/kaggle/configs/phase5.json": json_bytes(runtime),
    })
    inputs.update({name: (ROOT / name.removeprefix("shared/")).read_bytes()
                   for name in DEVELOPMENT_FILES - inputs.keys()})
    manifest = {
        "schema_version": 1, "package_kind": PACKAGE_KIND, "purpose": "train_and_validate",
        "data_class": "synthetic" if synthetic else "frozen", "dataset_id": dataset_id, "seed": 42,
        "source_sha256": upstream,
        "files": {name: {"bytes": len(body), "sha256": sha256(body).hexdigest()} for name, body in inputs.items()},
    }
    manifest_body = json_bytes(manifest)
    manifest_sha = sha256(manifest_body).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage in the destination directory so Windows applies its normal file
    # inheritance, rather than inheriting the private ACL of mkdtemp().
    with NamedTemporaryFile(dir=destination.parent, prefix=".spellcontext-", suffix=".zip", delete=False) as temporary:
        archive_path = Path(temporary.name)
    try:
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for name, body in sorted({**inputs, "manifest.json": manifest_body}.items()):
                entry = ZipInfo(name)
                entry.create_system = 0  # MS-DOS / Windows ZIP attributes
                entry.external_attr = 0x20  # DOS archive attribute for a regular file
                archive.writestr(entry, body, compress_type=ZIP_DEFLATED)
        verify_development_zip(archive_path, manifest_sha, synthetic=synthetic)
        archive_path.replace(destination)
    finally:
        archive_path.unlink(missing_ok=True)
    return {"archive": destination.name, "archive_sha256": digest_file(destination),
            "manifest_sha256": manifest_sha, "bytes": destination.stat().st_size, "files": len(inputs) + 1}


if __name__ == "__main__":
    result = build_package(READY / DEVELOPMENT_NAME)
    (READY / "development_checksums.json").write_bytes(json_bytes(result))
    print(json_bytes(result).decode(), end="")
