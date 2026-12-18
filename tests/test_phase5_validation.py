import pytest
from types import SimpleNamespace

from spellcontext.candidate_generator import CandidateGenerator
from spellcontext.error_model import ErrorModel, ErrorModelConfig
from spellcontext.noisy_channel import NoisyChannelCorrector
from spellcontext.phase5_run import Phase5Run
from spellcontext.phase5_validation import Checkpoint, Pair, PairedPredictor, error_examples, metrics_for, prediction_rows
from spellcontext.unigram_model import UnigramLanguageModel


def test_paired_metrics_keep_unreachable_targets_and_duplicate_observations(tmp_path):
    unigram = UnigramLanguageModel.fit(["a", "a", "bb"])
    channel = ErrorModel.fit([("bb", "b")] * 12, ErrorModelConfig(alphabet="ab"))
    generator = CandidateGenerator(unigram.vocabulary)
    corrector = NoisyChannelCorrector(generator, unigram, channel)
    pairs = [Pair("p1", "b", "bb"), Pair("p2", "b", "a"), Pair("p3", "aaaaaa", "bbbbbb")]
    predictor = PairedPredictor(generator, corrector, pairs)
    path = tmp_path / "checkpoint.sqlite3"
    checkpoint = Checkpoint(path, "run")
    for observed in predictor.targets:
        checkpoint.store(observed, predictor.score(observed))
    resumed = Checkpoint(path, "run")
    assert resumed.results == checkpoint.results
    rows = prediction_rows(pairs, resumed.results, unigram.vocabulary, {"b"})
    metrics = metrics_for(rows, resumed.results)
    assert metrics["pairs"] == 3
    assert metrics["models"]["M1"]["top3"] == {"count": 2, "denominator": 3, "percent": 200 / 3}
    assert metrics["models"]["M0"]["top3_covered"]["denominator"] == 2
    assert metrics["diagnostics"]["oov_beyond_overlap"]["count"] == 1
    assert metrics["diagnostics"]["empty_candidates"]["count"] == 1
    assert metrics["latency_unique_observed"]["paired"]["count"] == 2
    examples, counts = error_examples(rows)
    assert len(examples) >= 3 and counts["ambiguous within validation"] == 2
    with pytest.raises(ValueError, match="checkpoint does not match"):
        Checkpoint(path, "different")


def test_shared_candidate_scoring_matches_existing_entry_point():
    unigram = UnigramLanguageModel.fit(["a", "a", "bb"])
    channel = ErrorModel.fit([("bb", "b")], ErrorModelConfig(alphabet="ab"))
    generator = CandidateGenerator(unigram.vocabulary)
    corrector = NoisyChannelCorrector(generator, unigram, channel)
    retrieved = generator.generate("b")
    for mode in ("M0", "M1"):
        assert corrector.rank_candidates("b", retrieved, mode=mode) == corrector.rank("b", mode=mode)
    assert generator.index_statistics()["posting_count"] > len(generator.vocabulary)


def test_deferred_validation_only_publishes_progress(tmp_path, monkeypatch):
    import spellcontext.phase5_run as workflow

    saved = []
    monkeypatch.setattr(workflow, "save_resume", lambda run: saved.append(run))
    run = Phase5Run.__new__(Phase5Run)
    run.output = tmp_path
    run.preflight_evidence = {"deferred_reason": "estimate exceeds budget"}
    run.predictor = SimpleNamespace(targets={"one", "two"})
    run.cache = SimpleNamespace(results={"one": {}})
    run.validation_pairs = [Pair("1", "one", "won"), Pair("2", "two", "too")]
    status = run.validate_all()
    assert status["status"] == "incomplete" and status["covered_checkpoint_pairs"] == 1
    assert saved == [run]
    assert "unavailable" in run.export_predictions()
    assert not (tmp_path / "metrics/validation_metrics.json").exists()
