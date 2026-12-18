"""Vercel entrypoint for the internal SpellContext demo API."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from app.backend.config import Settings
from app.backend.main import create_app

# Vercel's private binding routes requests to this entrypoint. The frontend owns public assets.
app = create_app(Settings(root=ROOT, model_mode="demo"), trusted_hosts=None, serve_frontend=False)
