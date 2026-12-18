from hashlib import sha256
import json

import pytest

from spellcontext.phase6_inputs import DevelopmentInputs


def test_pinned_inputs_allow_train_fit_and_validation_only(tmp_path):
    files = {
        "train/big.txt": b"there are stars\n",
        "train/birkbeck.csv": b"pair_id,correct_normalized,misspelling_normalized\nt1,car,cat\n",
        "validation/big.txt": b"a cat ran\n",
        "validation/big_sentences.csv": b"sentence_id,text_line\nv1,1\n",
        "validation/birkbeck.csv": b"pair_id,correct_normalized,misspelling_normalized\np1,cat,dat\np2,ran,cat\n",
        "shared/kaggle/configs/phase6.json": json.dumps({
            "selection_split": "validation", "fit_split": "train", "seed": 42,
            "max_distance": 2, "include_original": False,
            "bigram_alpha": [0.01, 0.1, 1.0], "context_weight": [0, 0.25, 0.5, 1, 2],
        }).encode(),
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    manifest = {
        "package_kind": "spellcontext.phase6.development", "schema_version": 1,
        "fit_split": "train", "selection_split": "validation", "seed": 42,
        "files": {name: {"bytes": len(content), "sha256": sha256(content).hexdigest()}
                  for name, content in files.items()},
    }
    raw = json.dumps(manifest).encode()
    (tmp_path / "manifest.json").write_bytes(raw)
    pin = sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="manifest does not match"):
        DevelopmentInputs(tmp_path, "0" * 64)
    supplied = DevelopmentInputs(tmp_path, pin)
    with supplied.training_sentences() as sentences:
        assert list(sentences) == [["there", "are", "stars"]]
    assert supplied.validation_benchmark().audit["eligible_pairs_before_matching"] == 2
    results = supplied.validation_benchmark(exclude_training_observed=True)
    assert results.audit["pair_exclusions"]["excluded_observed"] == 1
    assert results.examples[0].corrupted == ("a", "dat", "ran")
    assert len(supplied.tuning_grid()) == 15
    (tmp_path / "validation/big.txt").write_bytes(b"a bat ran\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        supplied.validation_benchmark()
