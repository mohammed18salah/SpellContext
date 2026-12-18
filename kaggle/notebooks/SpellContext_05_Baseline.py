"""Synchronized source for SpellContext_05_Baseline.ipynb."""

if __name__ == "__main__":

    # 01 — Project introduction
    import os
    import sys
    from pathlib import Path
    from pprint import pprint

    if sys.version_info < (3, 11):
        raise RuntimeError("Phase 5 requires Python 3.11 or newer")
    sys.dont_write_bytecode = True
    INPUT_ROOT = Path('/kaggle/input')
    WORKING_ROOT = Path('/kaggle/working')
    SYNTHETIC_FIXTURE = False
    MANIFEST_SHA256 = '280b52b895fe39e3bf3edf36c1305b2c4613b1795960a846fa161996076c165e'
    WORKFLOW_SHA256 = '4cd6f1ed6f8234b921366d0a8bd6a8e732424ec08d096c2c73dee02701b6eeca'
    if not SYNTHETIC_FIXTURE and (sys.platform != "linux" or not WORKING_ROOT.is_dir() or not INPUT_ROOT.is_dir()):
        raise RuntimeError("Run the real Phase 5 notebook only in a Kaggle session")
    os.environ["MPLCONFIGDIR"] = str(WORKING_ROOT / ".spellcontext-matplotlib")
    print("Synthetic integration fixture" if SYNTHETIC_FIXTURE else "Phase 5 Kaggle baseline validation")

    # 02 — Environment and package discovery
    """Standard-library bootstrap. This file is embedded in the Kaggle notebook."""

    import json
    import stat
    from hashlib import file_digest, sha256
    from pathlib import Path, PurePosixPath
    from tempfile import mkdtemp
    from zipfile import ZipFile

    PACKAGE_KIND = "spellcontext.phase5.development"
    DEVELOPMENT_NAME = "SpellContext_Development.zip"
    RESUME_NAME = "SpellContext_Phase5_Resume.zip"
    SPLITS = ("train", "validation")
    SPLIT_FILES = ("big.txt", "big_sentences.csv", "birkbeck.csv")
    PACKAGE_MODULES = (
        "__init__", "_probability", "candidate_evaluation", "candidate_generator", "data_sources",
        "datasets", "edit_alignment", "edit_distance", "error_model", "model_artifact",
        "noisy_channel", "training", "unigram_model", "phase5_input", "phase5_run",
        "phase5_validation", "phase5_reporting",
    )
    DEVELOPMENT_FILES = frozenset((
        "dataset_metadata.json", "shared/requirements.txt", "shared/kaggle/configs/phase4.json",
        "shared/kaggle/configs/phase5.json", "shared/scripts/train_noisy_channel.py",
        *(f"{split}/{name}" for split in SPLITS for name in SPLIT_FILES),
        *(f"shared/src/spellcontext/{name}.py" for name in PACKAGE_MODULES),
    ))
    RESUME_FILES = frozenset((
        "models/noisy_channel.json", "metadata/model_checksums.json", "metadata/training_statistics.json",
        "metadata/environment.json", "predictions/validation_checkpoint.sqlite3",
    ))


    def digest_file(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()


    def checked_zip_members(archive, paths):
        """Require an exact archive file list and reject links and unsafe names."""
        entries = {}
        directory_names = set()
        allowed_dirs = {parent.as_posix() for path in paths for parent in PurePosixPath(path).parents}
        for info in archive.infolist():
            name = info.filename.rstrip("/") if info.is_dir() else info.filename
            leaf = PurePosixPath(name)
            mode = stat.S_IFMT(info.external_attr >> 16)
            if (name != leaf.as_posix() or leaf.is_absolute() or ".." in leaf.parts
                    or "\\" in name or ":" in name or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
                    or name in entries or name in directory_names or info.flag_bits & 1):
                raise ValueError(f"unsafe or repeated archive member: {info.filename}")
            if info.is_dir():
                if name not in allowed_dirs or mode == stat.S_IFREG:
                    raise ValueError(f"unexpected archive directory: {name}")
                directory_names.add(name)
            else:
                if name not in paths or mode == stat.S_IFDIR:
                    raise ValueError(f"unexpected archive file: {name}")
                entries[name] = info
        if entries.keys() != paths:
            raise ValueError(f"archive is missing files: {sorted(paths - entries.keys())}")
        return entries


    def _checked_manifest(raw, manifest_sha, synthetic):
        if sha256(raw).hexdigest() != manifest_sha:
            raise ValueError("development manifest does not match this notebook's pinned SHA-256")
        manifest = json.loads(raw)
        if (manifest.get("schema_version") != 1 or manifest.get("package_kind") != PACKAGE_KIND
                or manifest.get("purpose") != "train_and_validate" or manifest.get("seed") != 42
                or manifest.get("data_class") != ("synthetic" if synthetic else "frozen")
                or not isinstance(manifest.get("source_sha256"), dict)
                or set(manifest.get("files", {})) != DEVELOPMENT_FILES):
            raise ValueError("incompatible Phase 5 development manifest")
        return manifest


    def verify_development_zip(archive_path, manifest_sha, *, synthetic=False, extract_to=None):
        """Verify bytes, optionally writing only named and verified members."""
        with ZipFile(archive_path) as archive:
            entries = checked_zip_members(archive, DEVELOPMENT_FILES | {"manifest.json"})
            if entries["manifest.json"].file_size > 100_000:
                raise ValueError("development manifest exceeds size limit")
            raw = archive.read("manifest.json")
            manifest = _checked_manifest(raw, manifest_sha, synthetic)
            for name, record in manifest["files"].items():
                if entries[name].file_size != record["bytes"]:
                    raise ValueError(f"archive size mismatch: {name}")
                content = archive.read(name)
                if sha256(content).hexdigest() != record["sha256"]:
                    raise ValueError(f"archive checksum mismatch: {name}")
                if extract_to is not None:
                    path = extract_to / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
            if extract_to is not None:
                (extract_to / "manifest.json").write_bytes(raw)
        return manifest


    def _inventory(root):
        if not root.is_dir():
            raise ValueError(f"missing input directory: {root}")
        files = set()
        for path in root.rglob("*"):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError(f"unsupported input entry: {path}")
            if path.is_file():
                files.add(path)
        return files


    def find_development(input_root, work_root, manifest_sha, *, synthetic=False):
        """Discover exactly one pinned package and optionally one private resume ZIP."""
        files = _inventory(input_root)
        development = [path for path in files if path.name == "manifest.json"
                       or (path.suffix.lower() == ".zip" and path.name != RESUME_NAME)]
        resumes = [path for path in files if path.name == RESUME_NAME]
        if len(development) != 1 or len(resumes) > 1:
            raise ValueError("attach one Phase 5 development dataset and at most one Phase 5 resume ZIP")
        source = development[0]
        resume = resumes[0] if resumes else None
        if source.name == "manifest.json":
            root = source.parent
            expected = {root / name for name in DEVELOPMENT_FILES | {"manifest.json"}}
            if files - set(resumes) != expected:
                raise ValueError("mounted inputs contain extra or missing files; detach other datasets, including test data")
            manifest = _checked_manifest(source.read_bytes(), manifest_sha, synthetic)
            for name, row in manifest["files"].items():
                path = root / name
                if path.stat().st_size != row["bytes"] or digest_file(path) != row["sha256"]:
                    raise ValueError(f"mounted checksum mismatch: {name}")
        else:
            if files - set(resumes) != {source}:
                raise ValueError("attach only the Phase 5 development ZIP and optional resume ZIP")
            work_root.mkdir(parents=True, exist_ok=True)
            root = Path(mkdtemp(prefix=".spellcontext-input-", dir=work_root))
            manifest = verify_development_zip(source, manifest_sha, synthetic=synthetic, extract_to=root)
        return root, manifest, resume

    package_root, manifest, resume_zip = find_development(
        INPUT_ROOT, WORKING_ROOT, MANIFEST_SHA256, synthetic=SYNTHETIC_FIXTURE
    )
    if any(name == "spellcontext" or name.startswith("spellcontext.") for name in sys.modules):
        raise RuntimeError("Restart the kernel to clear previously imported SpellContext modules")
    sys.path.insert(0, str(package_root / "shared/src"))
    from spellcontext.phase5_run import Phase5Run

    run = Phase5Run(package_root, manifest, MANIFEST_SHA256, WORKING_ROOT, WORKFLOW_SHA256,
                    resume_zip, synthetic=SYNTHETIC_FIXTURE)
    pprint(run.environment())

    # 03 — Dataset and split verification
    pprint(run.verify_data())

    # 04 — Training data exploration
    pprint(run.explore_training())

    # 05 — Fit the unigram distribution
    pprint(run.fit_unigram())

    # 06 — Fit the error channel
    pprint(run.fit_channel())
    print("Nonzero directed substitution counts:")
    pprint({source: {target: count for target, count in row.items() if count}
            for source, row in run.channel.substitution_counts.items() if any(row.values())})

    # 07 — Build the candidate index
    pprint(run.build_index())

    # 08 — Freeze models before validation
    pprint(run.freeze())

    # 09 — Validation performance preflight
    pprint(run.preflight())

    # 10 — Full paired validation
    pprint(run.validate_all())
    pprint(run.measure_validation())

    # 11 — Detailed predictions
    pprint(run.export_predictions())

    # 12 — Validation error analysis
    pprint(run.analyze_errors())

    # 13 — Scientific figures
    pprint(run.charts())

    # 14 — Downloadable artifacts
    pprint(run.export())
