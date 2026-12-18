"""Versioned JSON serialization with a checked canonical payload digest."""

import hashlib
from hmac import compare_digest
import json
from pathlib import Path

from .data_sources import sha256_file, write_json
from .error_model import ErrorModel
from .unigram_model import UnigramLanguageModel


def _digest(value: dict) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def save_model_artifact(path: Path, unigram: UnigramLanguageModel, error_model: ErrorModel, metadata: dict) -> dict:
    """Save both fitted tables and return their payload and file checksums."""
    if not isinstance(metadata, dict):
        raise ValueError("model metadata must be a JSON object")
    payload = {
        "kind": "spellcontext.noisy_channel", "schema_version": 1, "unigram": unigram.to_dict(),
        "error_model": error_model.to_dict(), "metadata": metadata,
    }
    checksum = _digest(payload)
    write_json(path, {"payload": payload, "payload_sha256": checksum})
    return {"file": path.name, "sha256": sha256_file(path), "payload_sha256": checksum}


def load_model_artifact(path: Path) -> tuple[UnigramLanguageModel, ErrorModel, dict]:
    """Verify the artifact structure and checksum before reconstructing models."""
    envelope = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(envelope, dict) or set(envelope) != {"payload", "payload_sha256"}:
        raise ValueError("invalid model artifact envelope")
    payload, checksum = envelope["payload"], envelope["payload_sha256"]
    if (not isinstance(payload, dict) or not isinstance(checksum, str) or not checksum.isascii()
            or not compare_digest(checksum, _digest(payload))):
        raise ValueError("model artifact payload checksum mismatch")
    if (set(payload) != {"kind", "schema_version", "unigram", "error_model", "metadata"}
            or payload["kind"] != "spellcontext.noisy_channel" or type(payload["schema_version"]) is not int
            or payload["schema_version"] != 1 or not isinstance(payload["metadata"], dict)):
        raise ValueError("incompatible noisy-channel model schema")
    try:
        return (UnigramLanguageModel.from_dict(payload["unigram"]),
                ErrorModel.from_dict(payload["error_model"]), payload["metadata"])
    except TypeError as error:
        raise ValueError("invalid model artifact parameters") from error
