from urllib.error import HTTPError, URLError

import pytest

from spellcontext import data_sources


def test_retry_and_publisher_fallback_preserve_exact_bytes(tmp_path, monkeypatch):
    source = data_sources.SOURCES[1]
    body = b"$word\r\nwrod\r\n"
    calls = []

    def fetch(url, timeout):
        calls.append((url, timeout))
        if url == source.urls[0]:
            raise HTTPError(url, 404, "Not Found", {}, None)
        if len(calls) == 2:
            raise URLError("temporary connection error")
        return body, {"response_url": url}

    monkeypatch.setattr(data_sources, "_fetch", fetch)
    monkeypatch.setattr(data_sources, "sleep", lambda _: None)
    result = data_sources.acquire_source(source, tmp_path, timeout=7, attempts=3)
    assert calls == [(source.urls[0], 7), (source.urls[1], 7), (source.urls[1], 7)]
    raw = tmp_path / source.filename
    assert raw.read_bytes() == body
    assert data_sources.sha256_file(raw) == result["sha256"]
    assert len(result["failed_attempts"]) == 2
    assert data_sources.acquire_source(source, tmp_path, timeout=7, attempts=3) == result
    assert len(calls) == 3
    raw.write_bytes(b"$word\nchanged\n")
    with pytest.raises(ValueError, match="does not match"):
        data_sources.acquire_source(source, tmp_path, timeout=7, attempts=3)
    assert raw.read_bytes() == b"$word\nchanged\n"


@pytest.mark.parametrize("body", (b"", b"\r\n", b"<!-- error --><html>Not Found</html>", b"no headers"))
def test_rejects_invalid_download_without_creating_raw_file(tmp_path, monkeypatch, body):
    source = data_sources.SOURCES[1]
    monkeypatch.setattr(data_sources, "_fetch", lambda url, timeout: (body, {}))
    with pytest.raises(ValueError, match="could not download"):
        data_sources.acquire_source(source, tmp_path, timeout=7, attempts=1)
    assert not list(tmp_path.iterdir())
