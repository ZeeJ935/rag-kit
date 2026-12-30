"""Clean extracted blocks, fingerprint each document and register it.

Run: uv run python -m rag.ingest.clean

Reads data/parsed/, writes data/clean/ and records every document in the registry, which queues the
indexing work and keeps exact duplicates as aliases.
"""

import hashlib
import html
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

from rag import config
from rag.access import Access, rules_for
from rag.ingest.extract import ParsedDocument, load_parsed, parsed_path, read_metadata, save_parsed
from rag.registry import Registry

EVERYONE_SEES = Access()  # no rules
CLEANER_VERSION = 2  # raise it to clean every file again
TENANT = "default"

CHARACTERS = str.maketrans(
    {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "\u00a0": " ", "\u00ad": None,
     "\u200b": None, "\ufeff": None}
)  # fmt: skip
SHORTCODE = re.compile(r"\{\{\s*([<%])(.*?)[%>]\s*\}\}", re.DOTALL)
SHORTCODE_WORDS = re.compile(r'\b(?:title|summary|header)\s*=\s*"([^"]*)"')
COMMENT = re.compile(r"<!--.*?(-->|$)", re.DOTALL)
HTML_TAG = re.compile(
    r"</?(?:a|abbr|b|br|code|details|div|em|hr|i|img|kbd|li|ol|p|span|strong|sub|summary|sup|table|tbody|td|"
    r"th|thead|tr|u|ul)\b[^>]*>",
    re.IGNORECASE,
)
ANCHOR = re.compile(r"\{:?\s*[#.][\w .#-]+\}")
RUNNING_SHARE = 0.4  # a line at the top or bottom of this share of pages is a header or footer


@dataclass
class Report:
    processed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    empty: list[str] = field(default_factory=list)  # nothing left to index


def shortcode_words(match: re.Match) -> str:
    """The part of a shortcode a reader sees: its titles, and the name shown by a label."""
    body = match.group(2)
    words = SHORTCODE_WORDS.findall(body)
    if body.split()[:1] == ["label"]:
        words += re.findall(r'\bname\s*=\s*"([^"]*)"', body)
    return f" {' '.join(words)} "


def strip_markup(text: str) -> str:
    """Remove Hugo and HTML markup from Markdown text, keeping the words a reader would see."""
    text = SHORTCODE.sub(shortcode_words, text)
    text = HTML_TAG.sub(" ", COMMENT.sub(" ", text))
    return html.unescape(ANCHOR.sub("", text))


def tidy(text: str, kind: str) -> str:
    text = unicodedata.normalize("NFC", text.translate(CHARACTERS))
    if kind == "code":
        return text.strip("\n")
    if kind == "table":
        lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
        return "\n".join(re.sub(r"-{3,}", "---", line.replace("| ---", "|---").replace("--- |", "---|"))
                         if set(line) <= set("|-: ") else line for line in lines if line)  # fmt: skip
    return " ".join(text.split())


def running_lines(doc: ParsedDocument) -> set[str]:
    """Lines that start or end many pages, with page numbers masked."""
    pages = defaultdict(list)
    for block in doc.blocks:
        if block.page is not None:
            pages[block.page].append(block)
    seen = defaultdict(set)
    for number, blocks in pages.items():
        for block in (blocks[0], blocks[-1]):
            if block.kind != "table" and len(block.text) < 150:
                seen[re.sub(r"\d+", "#", block.text)].add(number)
    needed = max(4, RUNNING_SHARE * doc.pages)
    return {line for line, numbers in seen.items() if len(numbers) >= needed}


def clean(doc: ParsedDocument) -> ParsedDocument:
    markdown = doc.doc_id.lower().endswith(".md")
    blocks = []
    for block in doc.blocks:
        text = strip_markup(block.text) if markdown and block.kind != "code" else block.text
        text = tidy(text, block.kind)
        # Rules and separators carry no words.
        if any(c.isalnum() for c in text):
            blocks.append(replace(block, text=text))
    repeated = running_lines(replace(doc, blocks=blocks))
    blocks = [b for b in blocks if b.page is None or re.sub(r"\d+", "#", b.text) not in repeated]
    return replace(doc, title=tidy(doc.title, "text"), blocks=blocks)


def content_hash(doc: ParsedDocument) -> str:
    """Fingerprint of the title and the text with its structure. Page numbers do not count."""
    parts = [doc.title] + [f"{b.kind}\x1f{b.level}\x1f{b.text}" for b in doc.blocks]
    return hashlib.sha256("\x1e".join(parts).encode("utf-8")).hexdigest()


def clean_all(parsed: Path, out: Path, registry: Registry, access: Access = EVERYONE_SEES) -> Report:
    """Clean what changed since the last run, then make the registry match every cleaned document."""
    report = Report()
    found = {read_metadata(path)["doc_id"]: read_metadata(path) for path in parsed.glob("*.parquet")}
    # Sorted, so both machines pick the same original among duplicates.
    for doc_id, meta in sorted(found.items()):
        try:
            stamp = f"{CLEANER_VERSION}:{meta['stamp']}"
            target = parsed_path(out, doc_id)
            if target.exists() and read_metadata(target)["stamp"] == stamp:
                doc = load_parsed(out, doc_id)
                report.skipped.append(doc_id)
            else:
                doc = clean(load_parsed(parsed, doc_id))
                if not doc.blocks:
                    report.empty.append(doc_id)
                    raise ValueError("no text left after cleaning")
                save_parsed(out, doc, stamp)
                report.processed.append(doc_id)
            # Every run, so a crash after saving the file cannot leave the document unregistered.
            registry.upsert_document(
                doc_id,
                tenant=TENANT,
                source=doc.source,
                content_hash=content_hash(doc),
                acl_groups=access.groups_for(doc_id),
            )
        except Exception as error:  # one bad file must not stop the batch
            report.failed[doc_id] = f"{type(error).__name__}: {error}"
    return report


def main() -> None:
    data = config.ROOT / "data"
    with Registry(data / "registry.db") as registry:
        access = rules_for(data / "access.toml", registry)
        report = clean_all(data / "parsed", data / "clean", registry, access)
        jobs = registry.job_counts()
    print(f"{len(report.processed)} processed, {len(report.skipped)} unchanged, {len(report.failed)} failed")
    print(f"jobs: {jobs}")
    for doc_id, error in report.failed.items():
        print(f"  {ascii(doc_id)}: {ascii(error)}")


if __name__ == "__main__":
    main()
