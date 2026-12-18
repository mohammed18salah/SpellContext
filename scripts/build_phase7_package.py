"""Assemble a deterministic Phase 7 release from an unchanged Phase 6 package."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from build_phase5_package import ROOT, json_bytes

sys.path.insert(0, str(ROOT / "src"))
from spellcontext.phase5_input import SPLITS, SPLIT_FILES, checked_zip_members, digest_file
from spellcontext.phase7_input import DEVELOPMENT_NAME, INPUT_KIND, PREFIX, verify_zip
from spellcontext.phase7_tuning import write_archive
from zipfile import ZipFile

READY = ROOT / "kaggle/ready"
DESTINATION = READY / "phase7" / DEVELOPMENT_NAME
PHASE6 = READY / "SpellContext_Phase6_Development.zip"
RECEIPT = ROOT / "evidence/experiments/phase5/independent_verification.json"
M1 = ROOT / "artifacts/models/phase5/noisy_channel.json"


def build_package(destination, phase6_entries, verification, config, *, synthetic=False):
    inner = json.loads(phase6_entries["manifest.json"])
    entries = {f"phase6/{name}": body for name, body in phase6_entries.items()}
    for module in ("phase5_input", "phase7_tuning", "phase7_reporting", "phase7_run"):
        entries[f"{PREFIX}{module}.py"] = (ROOT / f"src/spellcontext/{module}.py").read_bytes()
    entries["phase7_config.json"] = json_bytes(config)
    entries["phase5_verification.json"] = json_bytes(verification)
    manifest = {
        "schema_version": 1, "package_kind": INPUT_KIND, "synthetic_fixture": synthetic,
        "dataset_id": inner["dataset_id"], "phase6_manifest_sha256": sha256(phase6_entries["manifest.json"]).hexdigest(),
        "baseline_model_sha256": inner["baseline_model_sha256"],
        "files": {name: {"bytes": len(body), "sha256": sha256(body).hexdigest()} for name, body in entries.items()},
    }
    raw = json_bytes(manifest)
    entries["manifest.json"] = raw
    write_archive(destination, entries)
    pin = sha256(raw).hexdigest()
    verify_zip(destination, pin, synthetic=synthetic)
    return {"archive": destination.name, "sha256": digest_file(destination), "bytes": destination.stat().st_size,
            "files": len(entries), "manifest_sha256": pin,
            "phase6_manifest_sha256": manifest["phase6_manifest_sha256"],
            "baseline_model_sha256": manifest["baseline_model_sha256"]}


def verified_phase6():
    receipt = json.loads((READY / "phase6_development_checksums.json").read_text())
    if digest_file(PHASE6) != receipt["archive_sha256"]:
        raise ValueError("Phase 6 release archive changed")
    with ZipFile(PHASE6) as source:
        raw = source.read("manifest.json")
        if sha256(raw).hexdigest() != receipt["manifest_sha256"]:
            raise ValueError("Phase 6 release manifest changed")
        manifest = json.loads(raw)
        checked_zip_members(source, manifest["files"].keys() | {"manifest.json"})
        entries = {name: source.read(name) for name in manifest["files"]}
        if any(len(body) != manifest["files"][name]["bytes"] or
               sha256(body).hexdigest() != manifest["files"][name]["sha256"] for name, body in entries.items()):
            raise ValueError("Phase 6 source or dataset verification failed")
    snapshot = json.loads((ROOT / "evidence/logs/phase5_frozen_sha256.json").read_text())["unchanged_frozen_paths"]
    for split in SPLITS:
        for filename in SPLIT_FILES:
            name = f"{split}/{filename}"
            original = f"data/splits/{name}"
            if not sha256(entries[name]).hexdigest() == snapshot[original] == digest_file(ROOT / original):
                raise ValueError(f"frozen development dataset changed: {name}")
    for name, body in entries.items():
        if name.startswith("shared/src/") and body != (ROOT / name.removeprefix("shared/")).read_bytes():
            raise ValueError(f"frozen Phase 6 source changed: {name}")
    verification = json.loads(RECEIPT.read_text())
    if not (sha256(entries["baseline/noisy_channel.json"]).hexdigest() == manifest["baseline_model_sha256"]
            == verification["model_sha256"] == digest_file(M1)
            == digest_file(RECEIPT.parent / "models/noisy_channel.json")):
        raise ValueError("frozen M1 artifact changed")
    return {**entries, "manifest.json": raw}, verification


def main():
    entries, verification = verified_phase6()
    config = json.loads((ROOT / "kaggle/configs/phase7.json").read_text())
    receipt = build_package(DESTINATION, entries, verification, config)
    (DESTINATION.parent / "development_checksums.json").write_bytes(json_bytes(receipt))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
