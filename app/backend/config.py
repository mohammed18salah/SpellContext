from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_BODY_BYTES = 16_384
MAX_TEXT = 4_000
MAX_WORD = 48
MAX_TOKENS = 200


@dataclass(frozen=True, slots=True)
class Settings:
    root: Path = ROOT
    frontend_port: int = 5173
    model_mode: str = "frozen"

    @classmethod
    def from_environment(cls):
        port = int(os.environ.get("SPELLCONTEXT_FRONTEND_PORT", "5173"))
        if not 1 <= port <= 65535:
            raise ValueError("SPELLCONTEXT_FRONTEND_PORT must be a valid TCP port")
        mode = os.environ.get("SPELLCONTEXT_MODEL_MODE", "demo")
        if mode not in {"demo", "frozen", "reconstructed"}:
            raise ValueError("SPELLCONTEXT_MODEL_MODE must be demo, frozen, or reconstructed")
        return cls(frontend_port=port, model_mode=mode)

    @property
    def origins(self):
        return [f"http://127.0.0.1:{self.frontend_port}", f"http://localhost:{self.frontend_port}"]
