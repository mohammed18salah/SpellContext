"""Vercel entrypoint for the publicly redistributable SpellContext demo."""

import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from app.backend.config import Settings
from app.backend.main import create_app


def deployment_hosts() -> tuple[str, ...]:
    values = (
        "localhost",
        "127.0.0.1",
        os.getenv("VERCEL_URL", ""),
        os.getenv("VERCEL_BRANCH_URL", ""),
        os.getenv("VERCEL_PROJECT_PRODUCTION_URL", ""),
        *os.getenv("SPELLCONTEXT_DEPLOY_HOSTS", "").split(","),
    )
    pattern = re.compile(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?")
    hosts = (value.strip().lower() for value in values)
    return tuple(dict.fromkeys(host for host in hosts if pattern.fullmatch(host)))


app = create_app(Settings(root=ROOT, model_mode="demo"), trusted_hosts=deployment_hosts())
