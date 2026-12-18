"""Fetch and verify original corpus bytes and their provenance."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import tempfile
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Source:
    filename: str
    urls: tuple[str, ...]
    documentation: str


BIRKBECK_DOCS = "https://titan.dcs.bbk.ac.uk/~roger/corpora.html"
SOURCES = (
    Source("big.txt", ("https://norvig.com/big.txt",), "https://www.norvig.com/ngrams/"),
    # The author indexes the link as birkbeck.dat, but its href is missp.dat.
    Source("birkbeck.dat", (
        "https://titan.dcs.bbk.ac.uk/~roger/birkbeck.dat",
        "https://titan.dcs.bbk.ac.uk/~roger/missp.dat",
    ), BIRKBECK_DOCS),
)
MAX_BYTES = 32 * 1024 * 1024
HTML_TAG = re.compile(rb"<\s*(?:!doctype\s+html|html|head|body)\b", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    """Replace generated JSON atomically, including on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def decode_source(source: Source, body: bytes) -> tuple[str, str]:
    if not body.strip():
        raise ValueError("empty response")
    if len(body) > MAX_BYTES:
        raise ValueError(f"file exceeds {MAX_BYTES:,} bytes")
    if HTML_TAG.search(body[:8192]):
        raise ValueError("received an HTML page")
    if b"\x00" in body:
        raise ValueError("unexpected NUL byte")
    try:
        content, encoding = body.decode("utf-8-sig"), "utf-8-sig" if body.startswith(b"\xef\xbb\xbf") else "utf-8"
    except UnicodeDecodeError:
        if source.filename != "birkbeck.dat":
            raise ValueError(f"{source.filename} is not valid UTF-8") from None
        content, encoding = body.decode("cp1252"), "cp1252"
    if source.filename == "birkbeck.dat":
        lines = [line for line in content.splitlines() if line.strip()]
        if not lines or not lines[0].startswith("$") or not any(
            not line.startswith("$") for line in lines[1:]
        ):
            raise ValueError("expected a Birkbeck header followed by misspellings")
    elif len(re.findall(r"[A-Za-z]+", content[:8192])) < 3:
        raise ValueError("expected plain English running text")
    return content, encoding


def _fetch(url: str, timeout: float) -> tuple[bytes, dict]:
    request = Request(url, headers={
        "User-Agent": "SpellContext/1.0 (academic corpus preparation)",
        "Accept-Encoding": "identity",
    })
    with urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise ValueError(f"expected HTTP 200, received {response.status}")
        if not response.geturl().startswith("https://"):
            raise ValueError("download redirected away from HTTPS")
        content_type = response.headers.get_content_type()
        if content_type in {"text/html", "application/xhtml+xml"}:
            raise ValueError(f"unexpected content type {content_type}")
        expected_length = response.headers.get("Content-Length")
        if expected_length is not None and not 0 < int(expected_length) <= MAX_BYTES:
            raise ValueError(f"invalid Content-Length {expected_length}")
        body = response.read(MAX_BYTES + 1)
        if expected_length is not None and len(body) != int(expected_length):
            raise ValueError("response size differs from Content-Length")
        return body, {
            "response_url": response.geturl(),
            "content_type": content_type,
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
        }


def _download(source: Source, timeout: float, attempts: int) -> tuple[bytes, dict]:
    failures = []
    for url in source.urls:
        for attempt in range(1, attempts + 1):
            try:
                body, response_metadata = _fetch(url, timeout)
                _, encoding = decode_source(source, body)
                return body, {
                    **response_metadata,
                    "origin": "download",
                    "download_url": url,
                    "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                    "encoding": encoding,
                    "failed_attempts": failures,
                }
            except (OSError, HTTPException, ValueError) as error:
                failures.append({"url": url, "attempt": attempt, "error": str(error)})
                if isinstance(error, HTTPError) and 400 <= error.code < 500 and error.code not in {408, 429}:
                    break
                if attempt < attempts:
                    sleep(min(2 ** (attempt - 1), 4))
    detail = "; ".join(f"{item['url']} (attempt {item['attempt']}): {item['error']}" for item in failures)
    raise ValueError(f"could not download {source.filename}: {detail}")


def acquire_source(source: Source, raw_dir: Path, timeout: float, attempts: int) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / source.filename
    metadata_path = raw_dir / f"{source.filename}.source.json"
    if path.exists():
        body = path.read_bytes()
        _, encoding = decode_source(source, body)
        if metadata_path.exists():
            return verify_source(source, raw_dir)[1]
        metadata = {"origin": "pre-existing local file", "download_url": None, "encoding": encoding}
    else:
        body, metadata = _download(source, timeout, attempts)
        # Linking a completed temporary file publishes it without replacing an existing original.
        with tempfile.NamedTemporaryFile(dir=raw_dir, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            temporary.write_bytes(body)
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    metadata.update({
        "filename": source.filename,
        "requested_url": source.urls[0],
        "documentation": source.documentation,
        "bytes": len(body),
        "sha256": sha256(body).hexdigest(),
    })
    write_json(metadata_path, metadata)
    return metadata


def verify_source(source: Source, raw_dir: Path) -> tuple[str, dict]:
    path = raw_dir / source.filename
    body = path.read_bytes()
    metadata = json.loads((raw_dir / f"{source.filename}.source.json").read_text(encoding="utf-8"))
    if (metadata.get("filename") != source.filename or metadata.get("bytes") != len(body)
            or metadata.get("sha256") != sha256(body).hexdigest()):
        raise ValueError(f"{path} does not match its recorded source metadata")
    content, encoding = decode_source(source, body)
    if metadata.get("encoding") != encoding:
        raise ValueError(f"{path} does not match its recorded encoding")
    return content, metadata
