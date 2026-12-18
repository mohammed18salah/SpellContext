from collections import Counter
from hashlib import sha256
import json

import pytest
from fastapi.testclient import TestClient

from app.backend.config import ROOT, Settings
from app.backend.main import create_app
from app.backend.services.inference import ArtifactsError, verified_bytes

pytestmark = pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in (
        "artifacts/models/phase5/noisy_channel.json",
        "artifacts/models/phase7/bigram_v1.json",
        "evidence/experiments/phase8/archives/SpellContext_Phase8_Resume.zip",
    )),
    reason="the original frozen inference and case checkpoint are locally supplied research inputs",
)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(Settings(root=ROOT)), base_url="http://127.0.0.1") as instance:
        yield instance


def test_frozen_bundle_is_loaded_and_local_docs_are_available(client):
    readiness = client.get("/api/health").json()
    assert readiness == {"status": "ready", "models_ready": True, "evidence_ready": True, "message": None}
    model = client.get("/api/models").json()
    assert [row["id"] for row in model["models"]] == ["M0", "M1", "M2"]
    assert model["vocabulary_size"] == 26310 and model["alpha"] == .01
    assert model["context_weight"] == 1 and model["max_distance"] == 2 and not model["include_original"]
    assert client.get("/docs").status_code == 200
    assert "/api/compare" in client.get("/openapi.json").json()["paths"]


def test_broken_artifacts_return_structured_service_status(tmp_path):
    f = tmp_path / "sample.json"
    expected = sha256(b"{}").hexdigest()
    f.write_text("corrupted", encoding="utf-8")
    with pytest.raises(ArtifactsError, match="SHA-256"):
        verified_bytes(f, expected)
    with TestClient(create_app(Settings(root=tmp_path)), base_url="http://127.0.0.1") as unavailable:
        health = unavailable.get("/api/health")
        assert health.status_code == 503 and not health.json()["models_ready"]
        result = unavailable.post("/api/correct/word", json={"word":"acress"})
        assert result.status_code == 503 and result.json()["error"]["code"] == "artifacts_unavailable"


def test_word_result_contains_full_pool_and_ranks_are_deterministic(client):
    def call(path, payload):
        return client.post(path, json=payload).json()
    first = call("/api/correct/word", {"word": " Acress "})
    repeat = call("/api/candidates", {"mode":"word", "word":"acress"})
    assert first["original_input"] == " Acress " and first["observed"] == "acress"
    assert repeat["candidates"] == first["candidates"] and repeat["lexical_cache_hit"]
    assert len(first["candidates"]) == first["candidate_count"] > 3
    assert all(row["word"] != "acress" and row["edit_distance"] in (1,2) for row in first["candidates"])
    for model in first["top3"]:
        ranked = sorted(first["candidates"], key=lambda row: row["scores"][model]["rank"])
        assert [row["word"] for row in ranked[:3]] == first["top3"][model]
    for row in first["candidates"]:
        assert row["scores"]["M0"]["log_score"] == row["log_prior"]
        score = row["scores"]["M1"]
        assert score["log_score"] == pytest.approx(row["log_prior"]+score["log_error_likelihood"])


def test_context_requires_explicit_position_and_preserves_utf16_span(client):
    text = "Cafe\u0301🙂. The farm has ten acress of land."
    picked = client.post("/api/tokenize", json={"text":text}).json()["tokens"]
    selected = next(token for token in picked if token["text"] == "acress")
    original_bytes = text.encode("utf-16-le")
    assert original_bytes[2*selected["start"]:2*selected["end"]].decode("utf-16-le") == "acress"
    assert "cafe" not in {token["normalized"] for token in picked}
    response = client.post("/api/correct/context", json={"text":text,"position":selected["index"]}).json()
    assert response["original_input"] == text and response["selected_token"] == selected
    assert (response["left_context"], response["right_context"]) == ("ten","of")
    assert response["top3"]["M2"][0] == "acres"
    query = client.post("/api/compare", json={"mode":"context", "text":"I walked acress the street.", "position":2}).json()
    assert set(query["top3"]) == {"M0","M1","M2"} and query["top3"]["M2"][0] == "across"
    missing = client.post("/api/correct/context", json={"text":text})
    assert missing.status_code == 422 and missing.json()["error"]["fields"][0]["field"] == "body.position"


def test_sentence_edges_unknowns_and_empty_results(client):
    result = client.post("/api/correct/context", json={"text":"Hello. Acress.","position":1}).json()
    assert result["left_context"] == "<s>" and result["right_context"] == "</s>"
    unknown = client.post("/api/correct/context", json={"text":"Zzzzzzz acress.","position":1}).json()
    assert unknown["left_context"] == "zzzzzzz" and unknown["top3"]["M2"]
    empty = client.post("/api/correct/word",json={"word":"zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"}).json()
    assert empty["status"] == "no_candidates" and empty["candidate_count"] == 0 and empty["top3"] == {"M0":[],"M1":[]}


@pytest.mark.parametrize("payload", [{"word":""},{"word":"12cats"},{"word":"co-operate"},{"word":"multi word"},{"word":"x"*49}])
def test_invalid_isolated_inputs(payload, client):
    result = client.post("/api/correct/word", json=payload)
    assert result.status_code == 422
    assert result.json()["error"]["code"] == "invalid_input"


def test_limits_local_cors_and_edit_script(client):
    too_big = client.post("/api/correct/word", json={"word": "x"*20000})
    assert too_big.status_code == 413 and too_big.json()["error"]["code"] == "request_too_large"
    for origin, expected in (("http://127.0.0.1:5173", True), ("https://other.example", False)):
        result = client.options("/api/correct/word", headers={"Origin": origin, "Access-Control-Request-Method":"POST"})
        assert (result.headers.get("access-control-allow-origin") == origin) == expected
    edit = client.post("/api/explain", json={"source":"CA","target":"ABC"}).json()
    assert edit["distance"] == edit["matrix"][-1][-1] == 2
    assert [row["operation"] for row in edit["steps"]] == ["transposition","insertion"]
    assert edit["steps"][-1]["after"] == "abc"


def test_research_returns_audited_metrics_error_candidates_and_figures(client):
    local = json.loads((ROOT / "results/final/FINAL_RESULTS.json").read_bytes())["final_test"]["cohorts"]
    metrics = client.get("/api/research/metrics").json()
    assert {item["split"] for item in metrics["validation"]} == {"validation"}
    for row in metrics["final_test"]:
        audit = local[row["id"]]
        assert row["pairs"] == audit["pairs"] and row["covered"] == audit["covered"]
        for entry in row["models"]:
            for k in (1,3):
                assert entry[f"top{k}_count"] == audit["correct"][f"{entry['id']}_top{k}"]
    assert len(client.get("/api/research/experiments").json()["grid"]) == 15
    cases = client.get("/api/research/errors").json()
    assert {"feirne","acceed","firday"} <= {row["observed"] for row in cases}
    assert next(row for row in cases if row["observed"] == "feirne")["candidates"]
    figs = client.get("/api/research/figures").json()
    assert Counter(row["group"] for row in figs) == {"phase5_validation":11,"phase7_validation":10,"phase8_test":10}
    assert client.get(figs[-1]["svg"]).headers["content-type"] == "image/svg+xml"
    assert client.get("/api/research/figures/missing.svg").json()["error"]["code"] == "http_error"
