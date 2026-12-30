"""Accounts, kept in data/users.toml with salted password hashes.

Run: uv run python -m rag.api.users <name> [--group hr] [--group finance]
"""

import argparse
import getpass
import hashlib
import hmac
import json
import re
import secrets
import sys
import tomllib
from pathlib import Path

from rag import config

NAME = re.compile(r"[A-Za-z0-9_.@-]{1,64}")
PATH = config.ROOT / "data" / "users.toml"
MIN_PASSWORD = 8


def hash_password(password: str, salt: bytes) -> str:
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def load_users(path: Path) -> dict[str, dict]:
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def check(users: dict[str, dict], name: str, password: str) -> bool:
    stored = users.get(name, {}).get("password")
    # The same work for an unknown name, so timing does not show which names exist.
    salt = bytes.fromhex(stored.split("$")[1]) if stored else b"unknown-user"
    return hmac.compare_digest(hash_password(password, salt), stored or "")


def add_user(path: Path, name: str, password: str, *, tenant: str, groups: list[str]) -> None:
    """Add an account, or replace one of the same name."""
    for value in (name, tenant, *groups):
        if not NAME.fullmatch(value):
            raise ValueError(f"Not allowed as a name: {value!r}")
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"A password needs at least {MIN_PASSWORD} characters")
    users = load_users(path)
    users[name] = {"password": hash_password(password, secrets.token_bytes(16)), "tenant": tenant,
                   "groups": sorted(set(groups))}  # fmt: skip
    text = "".join(
        f"[{json.dumps(user)}]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in entry.items()) + "\n"
        for user, entry in users.items()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("name")
    args.add_argument("--group", action="append", default=[], help="repeat for several; all is added")
    args.add_argument("--tenant", default="default")
    options = args.parse_args()
    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Again: "):
        sys.exit("The two passwords differ")
    try:
        add_user(PATH, options.name, password, tenant=options.tenant, groups=["all", *options.group])
    except ValueError as error:
        sys.exit(str(error))
    print(f"Saved {options.name} in {PATH}")


if __name__ == "__main__":
    main()
