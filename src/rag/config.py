"""Settings from config/models.toml and the machine profile named in .env."""

import os
import tomllib
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


def models() -> dict:
    return tomllib.loads((ROOT / "config" / "models.toml").read_text(encoding="utf-8"))


def profile() -> dict:
    """This machine's profile, with its name under "name". There is no default."""
    load_dotenv(ROOT / ".env")
    profiles = models()["profiles"]
    name = os.environ.get("RAG_PROFILE")
    if name not in profiles:
        raise RuntimeError(f"Set RAG_PROFILE in .env to one of: {', '.join(profiles)}")
    return {"name": name, **profiles[name]}
