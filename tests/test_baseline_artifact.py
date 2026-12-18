from hashlib import sha256
import json

import pytest

from spellcontext.candidate_generator import CandidateGenerator
from spellcontext.error_model import ErrorModel, ErrorModelConfig
from spellcontext.model_artifact import load_model_artifact, save_model_artifact
from spellcontext.noisy_channel import NoisyChannelCorrector
from spellcontext.training import TrainingConfig, fit_from_development
from spellcontext.unigram_model import UnigramLanguageModel


def test_round_trip_is_byte_reproducible_and_detects_corruption(tmp_path):
    unigram = UnigramLanguageModel.fit(["a", "a", "bb"], alpha=0.5, unknown_policy="bucket")
    error = ErrorModel.fit([("bb", "b")], ErrorModelConfig(alphabet="ab"))
    path, duplicate = tmp_path / "model.json", tmp_path / "duplicate.json"
    receipt = save_model_artifact(path, unigram, error, {"synthetic": True, "seed": 42})
    loaded_unigram, loaded_error, metadata = load_model_artifact(path)
    second = save_model_artifact(duplicate, loaded_unigram, loaded_error, metadata)
    assert receipt["sha256"] == second["sha256"] == sha256(path.read_bytes()).hexdigest()
    assert metadata == {"synthetic": True, "seed": 42}
    generator = CandidateGenerator(unigram.vocabulary)
    assert (NoisyChannelCorrector(generator, unigram, error).rank("b") ==
            NoisyChannelCorrector(generator, loaded_unigram, loaded_error).rank("b"))
    corrupted = json.loads(path.read_text(encoding="utf-8"))
    corrupted["payload"]["unigram"]["counts"]["a"] = 100
    path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_model_artifact(path)


def test_incompatible_model_versions_and_structural_errors(tmp_path):
    model = UnigramLanguageModel.fit(["word"])
    with pytest.raises(ValueError, match="schema"):
        UnigramLanguageModel.from_dict({**model.to_dict(), "schema_version": 2})
    payload = ErrorModel.fit([]).to_dict()
    payload["operations"]["transposition"] = 3
    with pytest.raises(ValueError, match="inconsistent"):
        ErrorModel.from_dict(payload)
    path = tmp_path / "broken.json"
    path.write_text('{"wrong":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="envelope"):
        load_model_artifact(path)


def test_fit_reads_only_verified_training_inputs(tmp_path):
    files = {
        "train/big.txt": b"aa aa ba\n",
        "train/birkbeck.csv": b"pair_id,correct_normalized,misspelling_normalized\n1,aa,a\n",
        "validation/big.txt": b"\xff",
        "validation/birkbeck.csv": b"test sentinel",
        "test/big.txt": b"\xff",
    }
    for relative, content in files.items():
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    manifest = {
        "purpose": "train_and_validate", "dataset_id": "synthetic", "seed": 42,
        "files": {name: {"bytes": len(content), "sha256": sha256(content).hexdigest()}
                  for name, content in files.items()},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = TrainingConfig("synthetic", 0.0, "zero", 2, {"alphabet": "ab"}, 42, "out")
    unigram, channel, meta = fit_from_development(tmp_path, config)
    assert unigram.counts == {"aa": 2, "ba": 1}
    assert channel.training_stats.used == 1
    assert meta["training_data_sha256"].keys() == {"train/big.txt", "train/birkbeck.csv"}
    (tmp_path / "validation/big.txt").write_bytes(b"the changed validation file")
    other_unigram, other_channel, other_meta = fit_from_development(tmp_path, config)
    assert other_unigram.to_dict() == unigram.to_dict()
    assert other_channel.to_dict() == channel.to_dict()
    assert other_meta == meta
    (tmp_path / "train/big.txt").write_bytes(b"mutated training content")
    with pytest.raises(ValueError, match="training file failed manifest verification"):
        fit_from_development(tmp_path, config)


def test_m1_supports_an_in_memory_synthetic_model_without_artifacts():
    unigram = UnigramLanguageModel.fit(["ca", "abc"])
    error = ErrorModel.fit([("abc", "ca")], ErrorModelConfig(alphabet="abc"))
    engine = NoisyChannelCorrector(CandidateGenerator(unigram.vocabulary), unigram, error)
    assert engine.top_1("ca").word == "abc"
