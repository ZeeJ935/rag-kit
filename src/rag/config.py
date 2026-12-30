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


def service_url(variable: str, port: int) -> str:
    """A local service's address. "localhost" is replaced, because Windows tries IPv6 first and each
    request then waits about 2 seconds before reaching a service that listens on IPv4 only."""
    load_dotenv(ROOT / ".env")
    url = os.environ.get(variable) or f"http://127.0.0.1:{port}"
    return url.replace("//localhost", "//127.0.0.1")
