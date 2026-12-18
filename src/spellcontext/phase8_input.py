"""Pinned final-test input bootstrap. The notebook embeds this standard-library module."""

import json
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from shutil import rmtree
import stat
from tempfile import mkdtemp
from zipfile import BadZipFile, ZipFile

from .phase5_input import checked_zip_members, digest_file

PACKAGE = "SpellContext_Final_Evaluation.zip"
KIND = "spellcontext.phase8.final-evaluation"


def verify_manifest(raw, pin, synthetic):
    if sha256(raw).hexdigest() != pin:
        raise ValueError("final evaluation input manifest hash mismatch")
    manifest = json.loads(raw)
    if (manifest["schema_version"], manifest["kind"], manifest["split"], manifest["synthetic"]) != (1, KIND, "test", synthetic):
        raise ValueError("unexpected final evaluation package scope")
    return manifest


def verify_zip(path, pin, *, synthetic=False, target=None):
    with ZipFile(path) as archive:
        marker = archive.getinfo("manifest.json")
        if marker.file_size > 65536:
            raise ValueError("oversize evaluation manifest")
        raw = archive.read(marker)
        manifest = verify_manifest(raw, pin, synthetic)
        entries = checked_zip_members(archive, manifest["files"].keys() | {"manifest.json"})
        for name, record in manifest["files"].items():
            if entries[name].file_size != record["bytes"]:
                raise ValueError(f"unexpected evaluation input size: {name}")
            body = archive.read(entries[name])
            if sha256(body).hexdigest() != record["sha256"]:
                raise ValueError(f"evaluation input SHA256 mismatch: {name}")
            if target is not None:
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(body)
        if target is not None:
            (target / "manifest.json").write_bytes(raw)
    return manifest


def verify_tree(root, manifest):
    expected_source = {name for name in manifest["files"] if name.startswith("shared/src/")}
    local_source = {p.relative_to(root).as_posix() for p in (root / "shared/src").rglob("*") if p.is_file() or p.is_symlink()}
    if expected_source != local_source:
        raise ValueError("unexpected or missing files in evaluation source tree")
    for name, record in manifest["files"].items():
        path = root / name
        if (path.resolve() != path or not path.is_file() or path.stat().st_size != record["bytes"]
                or digest_file(path) != record["sha256"]):
            raise ValueError(f"extracted evaluation input mismatch: {name}")


def find_package(inputs, work, pin, *, synthetic=False):
    failures = []
    for marker in sorted(inputs.rglob("manifest.json")):
        if marker.is_symlink() or not (marker.parent / "evaluation_protocol.md").is_file() or marker.stat().st_size > 65536:
            continue
        try:
            manifest = verify_manifest(marker.read_bytes(), pin, synthetic)
            root = marker.parent.resolve()
            verify_tree(root, manifest)
            return root, manifest
        except (OSError, ValueError) as error:
            failures.append(str(error))
    for zipped in sorted(inputs.rglob(PACKAGE)):
        cache = work / f".spellcontext_phase8_{pin[:16]}"
        try:
            if cache.is_dir():
                manifest = verify_zip(zipped, pin, synthetic=synthetic)
                verify_tree(cache.resolve(), manifest)
            else:
                staging = Path(mkdtemp(prefix="phase8-input-", dir=work))
                try:
                    manifest = verify_zip(zipped, pin, synthetic=synthetic, target=staging)
                    staging.rename(cache)
                finally:
                    if staging.exists():
                        rmtree(staging)
            return cache.resolve(), manifest
        except (BadZipFile, OSError, ValueError, KeyError, RuntimeError) as error:
            failures.append(str(error))
    detail = "\n".join(failures) or "No matching Phase 8 input was mounted."
    raise FileNotFoundError(f"Attach the verified Phase 8 evaluation package.\n{detail}")
