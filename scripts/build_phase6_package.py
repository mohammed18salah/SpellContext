"""Build the Phase 7 development input with the original fitted baseline."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from build_phase5_package import ROOT, json_bytes
from import_phase5_evidence import EVIDENCE, MODEL

sys.path.insert(0, str(ROOT / "src"))
from spellcontext.data_sources import sha256_file, write_json
from spellcontext.phase5_input import SPLITS, SPLIT_FILES, checked_zip_members, verify_development_zip

READY = ROOT / "kaggle/ready"
DESTINATION = READY / "SpellContext_Phase6_Development.zip"
MODULES = (
    "__init__", "_probability", "bigram_model", "candidate_generator", "contextual_benchmark",
    "contextual_corrector", "data_sources", "datasets", "edit_alignment", "edit_distance", "error_model",
    "model_artifact", "noisy_channel", "phase5_validation", "phase6_inputs", "unigram_model",
)
MODEL_FILE = "baseline/noisy_channel.json"
RECEIPT_FILE = "baseline/model_checksums.json"


def main():
    previous = READY / "SpellContext_Development.zip"
    old_pin = json.loads((READY / "development_checksums.json").read_text())["manifest_sha256"]
    approved = verify_development_zip(previous, old_pin)
    imported = json.loads((EVIDENCE / "independent_verification.json").read_text())
    receipt = (EVIDENCE / "metadata/model_checksums.json").read_bytes()
    if (imported["development_manifest_sha256"] != old_pin
            or sha256_file(MODEL) != imported["model_sha256"] or MODEL.read_bytes() !=
            (EVIDENCE / "models/noisy_channel.json").read_bytes()):
        raise ValueError("frozen M1 artifact or its input manifest changed")
    with ZipFile(previous) as archive:
        dataset_files = {f"{split}/{name}" for split in SPLITS for name in SPLIT_FILES}
        payload = {name: archive.read(name)
                   for name in dataset_files | {"dataset_metadata.json", "shared/requirements.txt"}}
    snapshot = json.loads((ROOT / "evidence/logs/phase5_frozen_sha256.json").read_text())["unchanged_frozen_paths"]
    for name in dataset_files:
        path = f"data/splits/{name}"
        if not sha256(payload[name]).hexdigest() == snapshot[path] == sha256_file(ROOT / path):
            raise ValueError(f"frozen development split changed: {name}")
    payload.update({f"shared/src/spellcontext/{module}.py": (ROOT / f"src/spellcontext/{module}.py").read_bytes()
                    for module in MODULES})
    payload.update({
        MODEL_FILE: MODEL.read_bytes(), RECEIPT_FILE: receipt,
        "shared/kaggle/configs/phase6.json": (ROOT / "kaggle/configs/phase6.json").read_bytes(),
    })
    manifest = {
        "schema_version": 1, "package_kind": "spellcontext.phase6.development", "dataset_id": approved["dataset_id"],
        "seed": 42, "fit_split": "train", "selection_split": "validation",
        "phase5_run_key": imported["run_key"], "baseline_model_sha256": imported["model_sha256"],
        "phase5_development_manifest_sha256": old_pin, "source_sha256": approved["source_sha256"],
        "files": {name: {"bytes": len(data), "sha256": sha256(data).hexdigest()} for name, data in payload.items()},
    }
    manifest_body = json_bytes(manifest)
    entries = {**payload, "manifest.json": manifest_body}
    with NamedTemporaryFile(dir=READY, prefix=".spellcontext-phase6-", suffix=".zip", delete=False) as stream:
        staging = Path(stream.name)
    try:
        with ZipFile(staging, "w", compression=ZIP_DEFLATED) as archive:
            for name, body in sorted(entries.items()):
                info = ZipInfo(name)
                info.create_system = 0
                info.external_attr = 0x20
                archive.writestr(info, body, compress_type=ZIP_DEFLATED)
        with ZipFile(staging) as archive:
            checked_zip_members(archive, entries.keys())
            if archive.testzip() is not None or any(archive.read(name) != body for name, body in entries.items()):
                raise ValueError("Phase 6 development archive failed verification")
        staging.replace(DESTINATION)
    finally:
        staging.unlink(missing_ok=True)
    checksums = {"archive": DESTINATION.name, "archive_sha256": sha256_file(DESTINATION),
                 "manifest_sha256": sha256(manifest_body).hexdigest(), "files": len(entries),
                 "bytes": DESTINATION.stat().st_size, "baseline_model_sha256": manifest["baseline_model_sha256"]}
    write_json(READY / "phase6_development_checksums.json", checksums)
    print(json.dumps(checksums, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
