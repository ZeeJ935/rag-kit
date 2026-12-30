"""Cut cleaned documents into chunks along their structure.

Run: uv run python -m rag.ingest.chunk

A chunk stays inside one section and grows paragraph by paragraph towards the target size. Longer
paragraphs are cut at sentences, then at words. Tables stay whole unless they exceed the maximum, and
are then cut at rows with the header repeated. Small neighbouring chunks under the same parent heading
are joined. There is no overlap.

Sizes are counted on the embedded text, which is the title and section path followed by the body.
"""

import os
import re
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rag import config
from rag.ingest.extract import Block, ParsedDocument, load_parsed, parsed_path, read_metadata

CHUNKER_VERSION = 1  # code changes; `version` in config/models.toml names the chunking a collection uses
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
ID_SPACE = uuid.uuid5(uuid.NAMESPACE_URL, "rag/chunk")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    parent_id: str
    chunk_index: int
    section_path: list[str]
    text: str
    embed_text: str
    tokens: int
    page: int | None
    page_end: int | None


@dataclass
class Piece:
    """Text that must not be cut further, or a finished chunk before it is numbered."""

    path: tuple[str, ...]
    text: str
    pages: list[int] = field(default_factory=list)


@dataclass
class Report:
    processed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


def make_id(*parts: object) -> str:
    """A UUID, which Qdrant accepts as a point id, that depends only on the parts."""
    return str(uuid.uuid5(ID_SPACE, "\x1f".join(map(str, parts))))


def common_prefix(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
    length = 0
    while length < min(len(a), len(b)) and a[length] == b[length]:
        length += 1
    return a[:length]


class Chunker:
    def __init__(self, count: Callable[[str], int], *, target: int, maximum: int, version: int):
        self.count, self.target, self.maximum, self.version = count, target, maximum, version

    @property
    def settings(self) -> str:
        return f"{CHUNKER_VERSION}:{self.version}:{self.target}:{self.maximum}"

    def header(self, title: str, path: tuple[str, ...]) -> str:
        """Title and section path, shortened from the left when it would crowd out the body."""
        parts = [title] + [p for p in path if p != title]
        while len(parts) > 1 and self.count(" > ".join(parts)) > self.maximum // 4:
            parts.pop(0)
        text = " > ".join(parts)
        while self.count(text) > self.maximum // 4 and " " in text:
            text = text.rsplit(" ", 1)[0]
        return text

    def embed_text(self, title: str, piece: Piece) -> str:
        return f"{self.header(title, piece.path)}\n\n{piece.text}"

    def size(self, title: str, path: tuple[str, ...], text: str) -> int:
        return self.count(self.embed_text(title, Piece(path, text)))

    def split(self, text: str, fits: Callable[[str], bool]) -> list[str]:
        """Cut text into parts that fit: at sentences, then words, then characters."""
        if fits(text):
            return [text]
        ways = ((SENTENCE_END.split(text), " "), (text.split(), " "), (list(text), ""))
        units, joiner = next((way for way in ways if len(way[0]) > 1), ([], ""))
        if not units:
            return [text]
        parts, current = [], ""
        for unit in units:
            candidate = f"{current}{joiner}{unit}" if current else unit
            if fits(candidate):
                current = candidate
                continue
            if current:
                parts.append(current)
            if fits(unit):
                current = unit
            else:
                *done, current = self.split(unit, fits)
                parts += done
        return parts + [current] if current else parts

    def split_table(self, table: str, fits: Callable[[str], bool]) -> list[str]:
        if fits(table):
            return [table]
        lines = table.splitlines()
        header, rows = "\n".join(lines[:2]), lines[2:]
        # A header that leaves no room for rows is treated as ordinary text.
        if not rows or not fits(f"{header}\n| x |"):
            return self.split(table, fits)
        parts, current = [], []
        for row in rows:
            if fits("\n".join([header, *current, row])):
                current.append(row)
                continue
            if current:
                parts.append("\n".join([header, *current]))
                current = []
            if fits(f"{header}\n{row}"):
                current = [row]
            else:
                parts += [f"{header}\n{part}" for part in self.split(row, lambda t: fits(f"{header}\n{t}"))]
        return parts + (["\n".join([header, *current])] if current else [])

    def sections(self, doc: ParsedDocument) -> list[tuple[tuple[str, ...], list]]:
        """Blocks grouped under their heading path. A heading with nothing under it becomes its own body."""
        stack: list[tuple[int, str]] = []
        sections: list[tuple[tuple[str, ...], list]] = [((), [])]
        for block in doc.blocks:
            if block.kind == "heading":
                while stack and stack[-1][0] >= block.level:
                    stack.pop()
                stack.append((block.level, block.text))
                sections.append((tuple(text for _, text in stack), []))
            else:
                sections[-1][1].append(block)
        result = []
        for index, (path, blocks) in enumerate(sections):
            following = sections[index + 1][0] if index + 1 < len(sections) else ()
            if blocks:
                result.append((path, blocks))
            elif path and following[: len(path)] != path:
                result.append((path[:-1], [doc_block(path[-1])]))
        return result

    def pack(self, title: str, path: tuple[str, ...], blocks: list) -> list[Piece]:
        """Chunks of one section."""

        def fits(text: str) -> bool:
            return self.size(title, path, text) <= self.maximum

        chunks: list[Piece] = []
        for block in blocks:
            split = self.split_table if block.kind == "table" else self.split
            pages = [p for p in (block.page, block.page_end) if p is not None]
            for text in split(block.text, fits):
                if chunks:
                    last = chunks[-1]
                    joined = f"{last.text}\n\n{text}"
                    size = self.size(title, path, joined)
                    small = self.size(title, path, last.text) < self.target // 2
                    # Two parts of one table would repeat the header inside a chunk.
                    same_table = block.kind == "table" and text != block.text
                    if not same_table and (size <= self.target or (small and size <= self.maximum)):
                        last.text, last.pages = joined, last.pages + pages
                        continue
                chunks.append(Piece(path, text, list(pages)))
        return chunks

    def merge(self, title: str, chunks: list[Piece]) -> list[Piece]:
        """Join a small chunk to its neighbour when both sit under the same parent heading."""
        result: list[Piece] = []
        for piece in chunks:
            if result:
                last = result[-1]
                shared = common_prefix(last.path, piece.path)
                related = shared and len(shared) >= max(len(last.path), len(piece.path)) - 1
                small = min(self.size(title, c.path, c.text) for c in (last, piece)) < self.target // 3
                if related and small:
                    # Keep the headings that the shorter path no longer says.
                    before = "".join(f"{h}\n\n" for h in last.path[len(shared) :])
                    after = "".join(f"{h}\n\n" for h in piece.path[len(shared) :])
                    text = f"{before}{last.text}\n\n{after}{piece.text}"
                    if self.size(title, shared, text) <= self.maximum:
                        result[-1] = Piece(shared, text, last.pages + piece.pages)
                        continue
            result.append(piece)
        return result

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        sections = self.sections(doc)
        pieces = [piece for path, blocks in sections for piece in self.pack(doc.title, path, blocks)]
        chunks = []
        for index, piece in enumerate(self.merge(doc.title, pieces)):
            embed_text = self.embed_text(doc.title, piece)
            chunks.append(
                Chunk(
                    chunk_id=make_id(doc.doc_id, index, self.version),
                    parent_id=make_id(doc.doc_id, "parent", *piece.path, self.version),
                    chunk_index=index,
                    section_path=list(piece.path),
                    text=piece.text,
                    embed_text=embed_text,
                    tokens=self.count(embed_text),
                    page=min(piece.pages, default=None),
                    page_end=max(piece.pages, default=None),
                )
            )
        return chunks


def doc_block(text: str) -> Block:
    return Block("text", 0, text, None, None)


def default_chunker() -> Chunker:
    """Settings from config/models.toml, counting with the embedder's own tokenizer."""
    from transformers import AutoTokenizer

    settings = config.models()
    tokenizer = AutoTokenizer.from_pretrained(settings["embedder"]["name"])
    chunking = settings["chunking"]
    return Chunker(
        lambda text: len(tokenizer(text, verbose=False)["input_ids"]),
        target=chunking["target_tokens"],
        maximum=chunking["max_tokens"],
        version=chunking["version"],
    )


def save_chunks(out: Path, meta: dict[str, str], chunks: list[Chunk], stamp: str) -> None:
    schema = pa.schema(
        [("chunk_id", pa.string()), ("parent_id", pa.string()), ("chunk_index", pa.int32()),
         ("section_path", pa.list_(pa.string())), ("text", pa.string()), ("embed_text", pa.string()),
         ("tokens", pa.int32()), ("page", pa.int32()), ("page_end", pa.int32())],
        metadata={**meta, "stamp": stamp},
    )  # fmt: skip
    path = parsed_path(out, meta["doc_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist([asdict(c) for c in chunks], schema=schema), partial)
    os.replace(partial, path)


def load_chunks(out: Path, doc_id: str) -> list[Chunk]:
    return [Chunk(**row) for row in pq.read_table(parsed_path(out, doc_id)).to_pylist()]


def chunk_all(cleaned: Path, out: Path, chunker: Chunker) -> Report:
    """Chunk what changed since the last run. A document's file is replaced whole, so none are left over."""
    report = Report()
    for source in sorted(cleaned.glob("*.parquet")):
        meta = read_metadata(source)
        doc_id = meta["doc_id"]
        try:
            stamp = f"{chunker.settings}:{meta['stamp']}"
            target = parsed_path(out, doc_id)
            if target.exists() and read_metadata(target)["stamp"] == stamp:
                report.skipped.append(doc_id)
                continue
            doc = load_parsed(cleaned, doc_id)
            chunks = chunker.chunk(doc)
            if not chunks:
                raise ValueError("no chunks")
            save_chunks(out, {"doc_id": doc_id, "source": doc.source, "title": doc.title}, chunks, stamp)
            report.processed.append(doc_id)
        except Exception as error:  # one bad file must not stop the batch
            report.failed[doc_id] = f"{type(error).__name__}: {error}"
    return report


def main() -> None:
    data = config.ROOT / "data"
    report = chunk_all(data / "clean", data / "chunks", default_chunker())
    print(f"{len(report.processed)} processed, {len(report.skipped)} unchanged, {len(report.failed)} failed")
    for doc_id, error in report.failed.items():
        print(f"  {ascii(doc_id)}: {ascii(error)}")


if __name__ == "__main__":
    main()
