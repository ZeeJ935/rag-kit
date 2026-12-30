"""Extract files into ordered blocks and save one Parquet file per document.

Run: uv run python -m rag.ingest.extract

A block is a heading, paragraph, list item, table, code, caption or footnote, with its heading level
and, for PDF, its page number (the position in the file, starting at 1, not the printed number).
Pictures, tables of contents, page headers and page footers are left out. Scanned pages are not read.
"""

import hashlib
import io
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pypdfium2
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import AcceleratorOptions, HeadingHierarchyOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import InlineGroup, TableItem

from rag import config
from rag.registry import doc_id_from_path

EXTRACTOR_VERSION = 1  # raise it to extract every file again
SUFFIXES = (".docx", ".html", ".md", ".pdf")
KINDS = {
    "section_header": "heading",
    "title": "heading",
    "list_item": "list_item",
    "table": "table",
    "code": "code",
    "caption": "caption",
    "footnote": "footnote",
}
FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)
TITLE_LINE = re.compile(r"^title:\s*(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Block:
    kind: str
    level: int
    text: str
    page: int | None
    page_end: int | None


@dataclass
class ParsedDocument:
    doc_id: str
    source: str
    title: str
    pages: int
    blocks: list[Block]


@dataclass
class Report:
    extracted: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    empty: list[str] = field(default_factory=list)


def join_fragments(parts: list[str]) -> str:
    """Rebuild a paragraph that was split at links and emphasis."""
    text = ""
    for part in (p.strip() for p in parts):
        if not part:
            continue
        glue = "" if not text or part[0] in ".,;:!?)]'’" or text[-1] in "([" else " "
        text += glue + part
    return text


class NoText(ValueError):
    """The file was read and holds nothing to index."""


class Extractor:
    def __init__(self, device: str):
        options = PdfPipelineOptions(
            do_ocr=False,
            accelerator_options=AcceleratorOptions(device=device),
            # Without this every PDF heading is level 1 and section paths are lost.
            heading_hierarchy_options=HeadingHierarchyOptions(enabled=True),
        )
        self._converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )

    def extract(self, path: Path, *, doc_id: str, source: str) -> ParsedDocument:
        if path.stat().st_size == 0:
            raise NoText("empty file")
        title, target = "", path
        if path.suffix.lower() == ".md":
            text = path.read_text(encoding="utf-8-sig")
            front = FRONT_MATTER.match(text)
            if front:
                line = TITLE_LINE.search(front.group(1))
                title = line.group(1).strip("\"'") if line else ""
                text = text[front.end() :]
            target = DocumentStream(name=path.name, stream=io.BytesIO(text.encode("utf-8")))
        result = self._converter.convert(target, raises_on_error=False)
        if result.status != ConversionStatus.SUCCESS:
            errors = "; ".join(e.error_message for e in result.errors) or result.status.value
            raise ValueError(errors)
        blocks = list(self._blocks(result.document))
        if not blocks:
            raise NoText("no text found")
        if not title and path.suffix.lower() == ".pdf":
            title = self._pdf_title(path)
        if not title:
            title = next((b.text for b in blocks if b.kind == "heading"), path.stem)
        return ParsedDocument(doc_id, source, title, len(result.document.pages), blocks)

    @staticmethod
    def _pdf_title(path: Path) -> str:
        pdf = pypdfium2.PdfDocument(path)
        try:
            return pdf.get_metadata_value("Title").strip()
        finally:
            pdf.close()

    @staticmethod
    def _blocks(document):
        inline_children: set[str] = set()
        for item, _ in document.iterate_items(with_groups=True):
            if item.self_ref in inline_children:
                continue
            if isinstance(item, InlineGroup):
                children = [ref.resolve(document) for ref in item.children]
                inline_children.update(child.self_ref for child in children)
                text = join_fragments([getattr(child, "text", "") for child in children])
                label, provenance, level = "text", [p for c in children for p in getattr(c, "prov", [])], 0
            elif isinstance(item, TableItem):
                if item.label.value == "document_index":
                    continue
                text = item.export_to_markdown(doc=document)
                label, provenance, level = "table", item.prov, 0
            elif hasattr(item, "text"):
                text, label, provenance = item.text, item.label.value, item.prov
                level = getattr(item, "level", 1) if KINDS.get(label) == "heading" else 0
            else:
                continue
            if not text.strip():
                continue
            pages = [p.page_no for p in provenance]
            yield Block(
                KINDS.get(label, "text"),
                level,
                text.strip(),
                min(pages) if pages else None,
                max(pages) if pages else None,
            )


def parsed_path(out: Path, doc_id: str) -> Path:
    return out / f"{hashlib.sha256(doc_id.encode('utf-8')).hexdigest()[:24]}.parquet"


def save_parsed(out: Path, doc: ParsedDocument, stamp: str) -> None:
    schema = pa.schema(
        [("kind", pa.string()), ("level", pa.int16()), ("text", pa.string()),
         ("page", pa.int32()), ("page_end", pa.int32())],
        metadata={"doc_id": doc.doc_id, "source": doc.source, "title": doc.title,
                  "pages": str(doc.pages), "stamp": stamp},
    )  # fmt: skip
    path = parsed_path(out, doc.doc_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist([asdict(b) for b in doc.blocks], schema=schema), partial)
    os.replace(partial, path)  # a crash leaves the old file or the new one, never half


def read_metadata(path: Path) -> dict[str, str]:
    return {k.decode(): v.decode() for k, v in pq.read_schema(path).metadata.items()}


def load_parsed(out: Path, doc_id: str) -> ParsedDocument:
    path = parsed_path(out, doc_id)
    meta = read_metadata(path)
    blocks = [Block(**row) for row in pq.read_table(path).to_pylist()]
    return ParsedDocument(meta["doc_id"], meta["source"], meta["title"], int(meta["pages"]), blocks)


def extract_all(source: str, root: Path, out: Path, extractor: Extractor) -> Report:
    """Extract every supported file under root that changed since the last run."""
    report = Report()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES):
        doc_id = doc_id_from_path(source, root, path)
        try:
            stamp = f"{EXTRACTOR_VERSION}:{hashlib.sha256(path.read_bytes()).hexdigest()}"
            saved = parsed_path(out, doc_id)
            if saved.exists() and read_metadata(saved)["stamp"] == stamp:
                report.skipped.append(doc_id)
                continue
            save_parsed(out, extractor.extract(path, doc_id=doc_id, source=source), stamp)
            report.extracted.append(doc_id)
        except NoText as error:
            report.empty.append(doc_id)
            report.failed[doc_id] = str(error)
        except Exception as error:  # one bad file must not stop the batch
            report.failed[doc_id] = f"{type(error).__name__}: {error}"
    return report


def main() -> None:
    """Every folder under data/raw/ is a source."""
    extractor = Extractor(config.profile()["ingest_device"])
    for root in sorted(p for p in (config.ROOT / "data" / "raw").iterdir() if p.is_dir()):
        report = extract_all(root.name, root, config.ROOT / "data" / "parsed", extractor)
        print(f"{root.name}: {len(report.extracted)} extracted, {len(report.skipped)} unchanged, "
              f"{len(report.failed)} failed")  # fmt: skip
        for doc_id, error in report.failed.items():
            print(f"  {ascii(doc_id)}: {ascii(error)}")


if __name__ == "__main__":
    main()
