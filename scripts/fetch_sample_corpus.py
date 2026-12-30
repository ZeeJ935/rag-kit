"""Download the public sample corpus into data/raw/. Run: uv run python scripts/fetch_sample_corpus.py

The handbook is pinned to one commit so every machine gets the same files.
"""

import shutil
import ssl
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import truststore

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

HANDBOOK_REPO = "https://gitlab.com/gitlab-com/content-sites/handbook.git"
HANDBOOK_COMMIT = "3648f36ca0cbccf725678428a8d1e6a5fb123053"
HANDBOOK_SECTIONS = (
    "business-technology communication finance hiring leadership legal "
    "people-group people-policies product product-development total-rewards"
).split()
MIN_PAGE_BYTES = 500  # smaller pages are mostly redirects and stubs

NIST_URL = "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.{}.pdf"
USER_AGENT = "sample-corpus-fetch/1.0"
# Older publications live under a second pattern.
NIST_LEGACY_URL = "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication{}.pdf"
NIST_IDS = (
    "800-12r1 800-30r1 800-34r1 800-37r2 800-39 800-40r4 800-41r1 800-46r2 800-47r1 800-50r1 "
    "800-52r2 800-53r5 800-53Ar5 800-53B 800-55v1 800-60v1r1 800-61r3 800-63-3 800-63B 800-70r4 "
    "800-82r3 800-83r1 800-84 800-86 800-88r1 800-92 800-94 800-100 800-115 800-122 "
    "800-123 800-124r2 800-125 800-128 800-137 800-144 800-145 800-146 800-150 800-160v1r1 "
    "800-161r1 800-171r3 800-181r1 800-184 800-190 800-193 800-207 800-218 800-221 800-228"
).split()


def git(folder: str, *args: str) -> None:
    subprocess.run(["git", "-C", folder, "-c", "core.longpaths=true", *args], check=True)


def fetch_handbook() -> None:
    target = RAW / "handbook"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        git(tmp, "init", "-q")
        git(tmp, "remote", "add", "origin", HANDBOOK_REPO)
        git(tmp, "sparse-checkout", "set", *(f"content/handbook/{s}" for s in HANDBOOK_SECTIONS))
        git(tmp, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", HANDBOOK_COMMIT)
        git(tmp, "checkout", "-q", "FETCH_HEAD")
        source = Path(tmp) / "content" / "handbook"
        count = 0
        for section in HANDBOOK_SECTIONS:
            for page in sorted((source / section).rglob("*.md")):
                if page.is_symlink() or page.stat().st_size < MIN_PAGE_BYTES:
                    continue
                copy = target / page.relative_to(source)
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(page, copy)
                count += 1
    print(f"handbook: {count} pages")


def download(sp: str, context: ssl.SSLContext) -> tuple[bytes | None, str]:
    error = ""
    for url in (NIST_URL.format(sp), NIST_LEGACY_URL.format(sp.lower())):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=120, context=context) as response:
                body = response.read()
        except (urllib.error.URLError, TimeoutError) as failure:
            error = str(failure)
            continue
        if body.startswith(b"%PDF"):
            return body, ""
        error = "not a PDF"
    return None, error


def fetch_nist() -> None:
    target = RAW / "nist"
    target.mkdir(parents=True, exist_ok=True)
    failed = []
    # Verify with the operating system's certificate store, which builds chains Python's own check can miss.
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    for sp in NIST_IDS:
        path = target / f"NIST.SP.{sp}.pdf"
        if path.exists():
            continue
        body, error = download(sp, context)
        if body is None:
            failed.append(f"{sp} ({error})")
            continue
        path.write_bytes(body)
        time.sleep(1)  # be polite to the server
    print(f"nist: {len(list(target.glob('*.pdf')))} of {len(NIST_IDS)} PDFs")
    if failed:
        print("failed:", "; ".join(failed))


if __name__ == "__main__":
    fetch_handbook()
    fetch_nist()
