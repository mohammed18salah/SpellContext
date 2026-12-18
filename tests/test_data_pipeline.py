import csv
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from spellcontext.data_sources import SOURCES, acquire_source
from spellcontext.kaggle_package import SHARED_FILES, build_package
from spellcontext.prepare import DATASET_PROTOCOL, prepare_data


@pytest.fixture
def fixture_project(tmp_path):
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    (raw / "big.txt").write_bytes(b"Look at this. Meet my friend. Mind the gap. LOOK AT THIS!")
    (raw / "birkbeck.dat").write_bytes(b"$house\nhuse\n$horse\nhuse\n$mouse\nmoues\nmou se\n")
    for source in SOURCES:
        acquire_source(source, raw, timeout=1, attempts=1)
    return tmp_path, raw


def test_preparation_is_repeatable_and_does_not_replace_a_changed_split(fixture_project):
    root, raw = fixture_project
    first = prepare_data(raw, root, charts=False)
    assert first == prepare_data(raw, root, charts=False)
    with (root / "data/processed/birkbeck_pairs.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert next(row for row in rows if row["misspelling_original"] == "mou se")["split"] == ""
    assert first["big_txt"]["duplicate_normalized_sentences"] == 1
    changed = root / "data/splits/train/big.txt"
    changed.write_text("preserve this change\n", encoding="utf-8")
    with pytest.raises(ValueError, match="existing split differs"):
        prepare_data(raw, root, charts=False)
    assert changed.read_text(encoding="utf-8") == "preserve this change\n"


def test_export_is_deterministic_separated_and_checksum_validated(fixture_project):
    root, raw = fixture_project
    prepare_data(raw, root, charts=False)
    for entry in SHARED_FILES:
        path = root / entry
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")
    (root / "kaggle/configs/phase2.json").write_text(json.dumps({
        "seed": 42, "dataset_protocol": DATASET_PROTOCOL,
    }), encoding="utf-8")
    destination = root / "exports"
    result = build_package(root, destination)
    assert result == build_package(root, destination)
    for stage, prefixes in (("development", {"train", "validation", "shared"}),
                            ("evaluation", {"test"})):
        with ZipFile(destination / result["packages"][stage]["archive"]) as archive:
            assert {Path(name).parts[0] for name in archive.namelist()} == prefixes | {"manifest.json"}
    (root / "data/splits/test/big.txt").write_text("corrupt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        build_package(root, destination)
