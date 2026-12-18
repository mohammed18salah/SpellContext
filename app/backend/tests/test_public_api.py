from importlib.util import module_from_spec, spec_from_file_location

import pytest
from fastapi.testclient import TestClient

from app.backend.config import ROOT, Settings
from app.backend.main import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(Settings(root=ROOT, model_mode="demo")), base_url="http://127.0.0.1") as api:
        yield api


def test_public_demo_is_identified_and_offline(client):
    assert client.get("/api/health").json()["model_mode"] == "demo"
    models = client.get("/api/models").json()
    assert models["mode"] == "demo"
    assert 0 < models["vocabulary_size"] < 100
    assert client.get("/docs").status_code == 200


def test_hosted_entrypoint_accepts_only_configured_hosts(monkeypatch):
    monkeypatch.setenv("VERCEL_URL", "spellcontext-preview.vercel.app")
    monkeypatch.setenv("VERCEL_BRANCH_URL", "spellcontext-main.vercel.app")
    monkeypatch.setenv("VERCEL_PROJECT_PRODUCTION_URL", "spellcontext.vercel.app")
    monkeypatch.setenv("SPELLCONTEXT_DEPLOY_HOSTS", "SpellContext.example, *.example")
    spec = spec_from_file_location("spellcontext_vercel", ROOT / "main.py")
    assert spec is not None and spec.loader is not None
    hosted = module_from_spec(spec)
    spec.loader.exec_module(hosted)

    with TestClient(hosted.app) as api:
        for host in (
            "spellcontext-preview.vercel.app",
            "spellcontext-main.vercel.app",
            "spellcontext.vercel.app",
            "spellcontext.example",
        ):
            health = api.get(f"https://{host}/api/health")
            assert health.status_code == 200
            assert health.json()["model_mode"] == "demo"
        assert api.get("https://unconfigured.example/api/health").status_code == 400


@pytest.mark.parametrize(("sentence", "position", "expected"), [
    ("I walked acress the street.", 2, "across"),
    ("The farm has ten acress of land.", 4, "acres"),
])
def test_demo_ranks_the_selected_word_in_context(client, sentence, position, expected):
    result = client.post("/api/correct/context", json={"text": sentence, "position": position}).json()
    assert result["selected_token"]["text"] == "acress"
    assert result["top3"]["M2"][0] == expected


def test_public_context_requires_a_position(client):
    response = client.post("/api/correct/context", json={"text": "I saw acress."})
    assert response.status_code == 422


@pytest.mark.parametrize(("sentence", "replacement"), [
    ("The farm has ten acress of land.", "acres"),
    ("I walked acress the street.", "across"),
])
def test_public_tokenization_marks_only_words_outside_demo_vocabulary(client, sentence, replacement):
    original = "😀 " + sentence
    result = client.post("/api/tokenize", json={"text": original}).json()
    marked = [result["tokens"][index] for index in result["unknown_indices"]]
    assert [token["text"] for token in marked] == ["acress"]
    utf16 = original.encode("utf-16-le")
    token = marked[0]
    assert utf16[2 * token["start"]:2 * token["end"]].decode("utf-16-le") == "acress"
    corrected = client.post("/api/tokenize", json={"text": original.replace("acress", replacement)}).json()
    assert corrected["unknown_indices"] == []


def test_demo_shares_pool_between_models(client):
    result = client.post("/api/compare", json={
        "mode": "context", "text": "The farm has ten acress of land.", "position": 4,
    }).json()
    words = {row["word"] for row in result["candidates"]}
    assert words and all(set(top) <= words for top in result["top3"].values())
    assert "acress" not in words


def test_public_aggregate_evidence_and_curated_cases(client):
    final = {row["id"]: row for row in client.get("/api/research/metrics").json()["final_test"]}
    assert final["isolated"]["pairs"] == 5219
    assert final["contextual"]["models"][-1]["top1_count"] == 946
    cases = client.get("/api/research/errors").json()
    assert {row["observed"] for row in cases} >= {"acceed", "feirne", "firday"}
    assert all(row["sentence"] is None and row["candidates"] == [] for row in cases)
    assert len(client.get("/api/research/experiments").json()["grid"]) == 15


def test_public_figures_are_available(client):
    figures = client.get("/api/research/figures").json()
    assert len(figures) == 5
    for figure in figures:
        assert client.get(figure["svg"]).headers["content-type"] == "image/svg+xml"
    assert client.get("/api/research/figures/missing.svg").status_code == 404


def test_unavailable_checkpoint_fails_explicitly(tmp_path):
    with TestClient(create_app(Settings(root=tmp_path)), base_url="http://127.0.0.1") as api:
        assert api.get("/api/health").status_code == 503
        assert api.post("/api/correct/word", json={"word": "acress"}).status_code == 503
