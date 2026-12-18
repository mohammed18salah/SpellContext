"""Standard-library bootstrap embedded in the notebook before project imports."""

import json
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
import stat
from tempfile import mkdtemp
from zipfile import BadZipFile, ZipFile

from .phase5_input import checked_zip_members, digest_file

DEVELOPMENT_NAME = "SpellContext_Development.zip"
INPUT_KIND = "spellcontext.phase7.development"
PREFIX = "phase6/shared/src/spellcontext/"


def verify_manifest(raw, pin, synthetic=False):
    if sha256(raw).hexdigest() != pin:
        raise ValueError("unexpected Phase 7 package manifest digest")
    manifest = json.loads(raw)
    if (manifest["package_kind"], manifest["schema_version"], manifest["synthetic_fixture"]) != (
        INPUT_KIND, 1, synthetic,
    ):
        raise ValueError("unexpected Phase 7 package kind or scope")
    return manifest


def verify_paths(root, manifest):
    expected = {name for name in manifest["files"] if name.startswith("phase6/")}
    actual = {path.relative_to(root).as_posix() for path in (root / "phase6").rglob("*")
              if path.is_file() or path.is_symlink()}
    if actual != expected:
        raise ValueError("unexpected or missing files in the extracted Phase 6 payload")
    for name, record in manifest["files"].items():
        path = root / name
        if (not path.is_file() or path.resolve() != root / name
                or path.stat().st_size != record["bytes"] or digest_file(path) != record["sha256"]):
            raise ValueError(f"invalid extracted development file: {name}")


def verify_zip(path, pin, *, synthetic=False, extract_to=None):
    with ZipFile(path) as archive:
        entry = archive.getinfo("manifest.json")
        if entry.file_size > 65536:
            raise ValueError("oversize development manifest")
        raw = archive.read(entry)
        manifest = verify_manifest(raw, pin, synthetic)
        entries = checked_zip_members(archive, manifest["files"].keys() | {"manifest.json"})
        for name, record in manifest["files"].items():
            if entries[name].file_size != record["bytes"]:
                raise ValueError(f"invalid development file size: {name}")
            body = archive.read(entries[name])
            if sha256(body).hexdigest() != record["sha256"]:
                raise ValueError(f"invalid development file checksum: {name}")
            if extract_to is not None:
                target = extract_to / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
        if extract_to is not None:
            (extract_to / "manifest.json").write_bytes(raw)
    return manifest


def find_package(input_root, work, pin, *, synthetic=False):
    """Discover only the pinned package and never extract unrelated archives."""
    failures = []
    for marker in sorted(input_root.rglob("manifest.json")):
        if (not (marker.parent / "phase6/manifest.json").is_file()
                or marker.is_symlink() or marker.stat().st_size > 65536):
            continue
        raw = marker.read_bytes()
        if sha256(raw).hexdigest() != pin:
            continue
        root = marker.parent.resolve()
        try:
            manifest = verify_manifest(raw, pin, synthetic)
            verify_paths(root, manifest)
        except (OSError, ValueError) as error:
            failures.append(f"{marker}: {error}")
            continue
        return root, manifest
    for archive_path in sorted(input_root.rglob(DEVELOPMENT_NAME)):
        try:
            cached = work / f".spellcontext_phase7_inputs_{pin[:16]}"
            if cached.is_dir():
                manifest = verify_zip(archive_path, pin, synthetic=synthetic)
                verify_paths(cached.resolve(), manifest)
            else:
                from shutil import rmtree

                staging = Path(mkdtemp(prefix="phase7-input-", dir=work))
                try:
                    manifest = verify_zip(archive_path, pin, synthetic=synthetic, extract_to=staging)
                    staging.rename(cached)
                finally:
                    if staging.exists():
                        rmtree(staging)
            return cached.resolve(), manifest
        except (OSError, ValueError, KeyError, RuntimeError, BadZipFile) as error:
            failures.append(f"{archive_path}: {error}")
    detail = "\n".join(failures) or "No matching archive or extracted manifest was found."
    raise FileNotFoundError(f"Attach the verified Phase 7 development package.\n{detail}")
