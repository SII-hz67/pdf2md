#!/usr/bin/env python
"""Convert PDFs into agent-friendly content.

This script is designed for both text PDFs and scanned PDFs:

1. It first tries lightweight text extraction with `pypdf`.
2. If the PDF appears to be scanned, it automatically tries OCR-capable
   backends (`docling`, then `marker`) when available.
3. It writes a stable output bundle for downstream agents:
   - document.md
   - document.txt
   - pages.jsonl
   - chunks.jsonl
   - manifest.json

Examples
--------
python pdf_to_agent.py current1.pdf current2.pdf
python pdf_to_agent.py current1.pdf --backend auto
python pdf_to_agent.py current1.pdf --backend docling
python pdf_to_agent.py current1.pdf --chunk-size 1800 --overlap 250
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from unlimited_ocr_backend import (
    DEFAULT_MODEL as DEFAULT_UNLIMITED_OCR_MODEL,
    UnlimitedOcrConfig,
    extract_pages as extract_pages_with_unlimited_ocr,
    make_config as make_unlimited_ocr_config,
)


ROOT = Path(__file__).resolve().parent
EXTRA_PACKAGE_DIRS = [ROOT / "packages2", ROOT / ".packages", ROOT / ".vendor"]
for package_dir in reversed(EXTRA_PACKAGE_DIRS):
    if package_dir.exists():
        sys.path.insert(0, str(package_dir))


SENTENCE_BREAK_CHARS = ".!?;。！？；"
DOCLING_ARTIFACTS_ENV = "DOCLING_ARTIFACTS_PATH"


@dataclass
class PageRecord:
    page: int
    text: str
    backend: str = ""


@dataclass
class ExtractionResult:
    backend_used: str
    pages: list[PageRecord]
    markdown: str | None
    requires_ocr: bool
    notes: list[str]
    fallback: dict[str, object] = field(default_factory=dict)


def parse_page_range_arg(value: str) -> tuple[int, int] | None:
    if not value.strip():
        return None
    match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", value)
    if not match:
        raise SystemExit("--page-range must look like 1-5")
    start = int(match.group(1))
    end = int(match.group(2))
    if start <= 0 or end < start:
        raise SystemExit("--page-range must be positive and increasing")
    return (start, end)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u0000", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_usable_text(text: str) -> bool:
    """Reject empty, tiny, or control-character-heavy extraction artifacts."""
    compact = "".join(char for char in text if not char.isspace())
    if len(compact) < 12:
        return False
    control_count = sum(
        1
        for char in compact
        if unicodedata.category(char).startswith("C")
    )
    if control_count / len(compact) > 0.02:
        return False
    without_urls = re.sub(r"(?:https?://|www\.)\S+", "", compact, flags=re.IGNORECASE)
    if sum(char.isalnum() for char in without_urls) < 8:
        return False
    meaningful_count = sum(char.isalnum() for char in compact)
    return meaningful_count / len(compact) >= 0.2


def has_usable_page_text(pages: Iterable[PageRecord]) -> bool:
    return any(is_usable_text(page.text) for page in pages)


def sanitize_name(name: str) -> str:
    safe = re.sub(r"[^\w.-]+", "_", name, flags=re.UNICODE).strip("._")
    return safe or "document"


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_pypdf_reader():
    from pypdf import PdfReader

    return PdfReader


def get_pdf_page_count(pdf_path: Path) -> int:
    try:
        PdfReader = load_pypdf_reader()
        return len(PdfReader(str(pdf_path)).pages)
    except Exception:
        return 0


def extract_pages_with_pypdf(
    pdf_path: Path,
    page_range: tuple[int, int] | None = None,
) -> list[PageRecord]:
    PdfReader = load_pypdf_reader()
    reader = PdfReader(str(pdf_path))
    page_count = len(reader.pages)
    start_page, end_page = page_range or (1, page_count)
    if start_page > page_count or end_page > page_count:
        raise ValueError(
            f"Requested page range {start_page}-{end_page} exceeds PDF page count {page_count}."
        )
    pages: list[PageRecord] = []
    for index in range(start_page, end_page + 1):
        page = reader.pages[index - 1]
        text = clean_text(page.extract_text() or "")
        pages.append(PageRecord(page=index, text=text))
    return pages


def extract_markdown_with_pymupdf4llm(
    pdf_path: Path,
    page_range: tuple[int, int] | None = None,
) -> str | None:
    try:
        import pymupdf4llm
    except ImportError:
        return None

    try:
        kwargs = {}
        if page_range:
            start_page, end_page = page_range
            kwargs["pages"] = list(range(start_page - 1, end_page))
        return clean_text(pymupdf4llm.to_markdown(str(pdf_path), **kwargs))
    except Exception:
        return None


def split_markdown_into_pages(
    markdown: str,
    page_count_hint: int,
    page_number_start: int = 1,
) -> list[PageRecord]:
    text = clean_text(markdown)
    if not text:
        return []

    page_matches = list(
        re.finditer(r"(?im)^(?:#*\s*)?(?:page|p)\s+(\d+)\b[:\-]?\s*$", text)
    )
    if page_matches:
        pages: list[PageRecord] = []
        for index, match in enumerate(page_matches):
            start = match.end()
            end = page_matches[index + 1].start() if index + 1 < len(page_matches) else len(text)
            page_number = int(match.group(1))
            page_text = clean_text(text[start:end])
            pages.append(PageRecord(page=page_number, text=page_text))
        if any(page.text for page in pages):
            return pages

    if page_count_hint > 1:
        paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
        if paragraphs:
            bucket_size = max(1, len(paragraphs) // page_count_hint)
            pages = []
            for offset in range(page_count_hint):
                start = offset * bucket_size
                end = len(paragraphs) if offset == page_count_hint - 1 else (offset + 1) * bucket_size
                page_text = clean_text("\n\n".join(paragraphs[start:end]))
                pages.append(PageRecord(page=page_number_start + offset, text=page_text))
            if any(page.text for page in pages):
                return pages

    return [PageRecord(page=page_number_start, text=text)]


def get_page_range_hint(pdf_path: Path, page_range: tuple[int, int] | None) -> tuple[int, int]:
    if page_range:
        start, end = page_range
        return (start, end - start + 1)
    return (1, get_pdf_page_count(pdf_path))


def build_markdown(pdf_name: str, pages: Iterable[PageRecord], preferred_markdown: str | None = None) -> str:
    if preferred_markdown and preferred_markdown.strip():
        markdown = preferred_markdown.strip()
        return markdown + ("\n" if not markdown.endswith("\n") else "")

    lines = [f"# {pdf_name}", ""]
    for page_record in pages:
        if not page_record.text:
            continue
        lines.append(f"## Page {page_record.page}")
        lines.append("")
        lines.append(page_record.text)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def chunk_page_text(page_records: Iterable[PageRecord], chunk_size: int, overlap: int) -> list[dict]:
    chunks: list[dict] = []
    chunk_index = 1
    step = max(1, chunk_size - overlap)

    for page_record in page_records:
        text = page_record.text.strip()
        if not text:
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(text_len, start + chunk_size)
            if end < text_len:
                paragraph_break = text.rfind("\n\n", start, end)
                sentence_break = max(text.rfind(char, start, end) for char in SENTENCE_BREAK_CHARS)
                best_break = max(paragraph_break, sentence_break)
                if best_break > start + max(200, chunk_size // 3):
                    end = best_break + 1

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": f"chunk-{chunk_index:05d}",
                        "page_start": page_record.page,
                        "page_end": page_record.page,
                        "char_start": start,
                        "char_end": end,
                        "char_count": len(chunk_text),
                        "text": chunk_text,
                        "ocr_backend": page_record.backend,
                    }
                )
                chunk_index += 1

            if end >= text_len:
                break
            start += step

    return chunks


def command_exists(command: str) -> bool:
    for path_dir in os_environ_path():
        candidate = Path(path_dir) / command
        if candidate.exists():
            return True
        if sys.platform.startswith("win"):
            exe_candidate = candidate.with_suffix(".exe")
            if exe_candidate.exists():
                return True
    return False


def os_environ_path() -> list[str]:
    return [item for item in os.environ.get("PATH", "").split(os.pathsep) if item]


def configure_docling_artifacts_path(project_root: Path = ROOT) -> Path | None:
    """Use an explicit Docling model path or discover the project-local bundle."""
    configured = os.environ.get(DOCLING_ARTIFACTS_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()

    local_models = project_root / ".docling-models"
    if not local_models.is_dir():
        return None

    resolved = local_models.resolve()
    os.environ[DOCLING_ARTIFACTS_ENV] = str(resolved)
    return resolved


def extract_docling_page_records(document: object) -> list[PageRecord]:
    """Export Docling content one physical page at a time."""
    document_pages = getattr(document, "pages", {})
    page_numbers = sorted(int(page_number) for page_number in document_pages)
    return [
        PageRecord(
            page=page_number,
            text=clean_text(document.export_to_markdown(page_no=page_number)),
        )
        for page_number in page_numbers
    ]


def extract_with_docling_local(pdf_path: Path, page_range: tuple[int, int] | None) -> ExtractionResult | None:
    configure_docling_artifacts_path()
    try:
        from docling.document_converter import DocumentConverter
    except ImportError:
        return None

    try:
        converter = DocumentConverter()
        kwargs = {"page_range": page_range} if page_range else {}
        result = converter.convert(str(pdf_path), **kwargs)
        markdown = clean_text(result.document.export_to_markdown())
        pages = extract_docling_page_records(result.document)
    except Exception as exc:
        return ExtractionResult(
            backend_used="docling",
            pages=[],
            markdown=None,
            requires_ocr=True,
            notes=[f"Docling failed: {exc}"],
        )

    if not pages:
        start_page, page_count_hint = get_page_range_hint(pdf_path, page_range)
        pages = split_markdown_into_pages(markdown, page_count_hint, page_number_start=start_page)
    return ExtractionResult(
        backend_used="docling",
        pages=pages,
        markdown=markdown,
        requires_ocr=not has_usable_page_text(pages),
        notes=[],
    )


def extract_with_docling_subprocess(
    pdf_path: Path,
    runner_python: str,
    page_range: tuple[int, int] | None,
) -> ExtractionResult:
    helper_code = """
import json
import sys
from docling.document_converter import DocumentConverter

source = sys.argv[1]
output_json = sys.argv[2]
page_start = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None
page_end = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None
converter = DocumentConverter()
kwargs = {"page_range": (page_start, page_end)} if page_start and page_end else {}
result = converter.convert(source, **kwargs)
document = result.document
markdown = document.export_to_markdown()
pages = [
    {
        "page": int(page_number),
        "text": document.export_to_markdown(page_no=int(page_number)),
    }
    for page_number in sorted(document.pages)
]
with open(output_json, "w", encoding="utf-8") as handle:
    json.dump({"markdown": markdown, "pages": pages}, handle, ensure_ascii=False)
""".strip()
    try:
        with tempfile.NamedTemporaryFile("w+", suffix=".json", delete=False, encoding="utf-8") as tmp_file:
            output_json = tmp_file.name
        completed = subprocess.run(
            [
                runner_python,
                "-c",
                helper_code,
                str(pdf_path),
                output_json,
                str(page_range[0]) if page_range else "",
                str(page_range[1]) if page_range else "",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        del completed
        payload = json.loads(Path(output_json).read_text(encoding="utf-8"))
        markdown = clean_text(payload.get("markdown", ""))
        pages = [
            PageRecord(page=int(row["page"]), text=clean_text(row.get("text", "")))
            for row in payload.get("pages", [])
        ]
    except Exception as exc:
        return ExtractionResult(
            backend_used="docling",
            pages=[],
            markdown=None,
            requires_ocr=True,
            notes=[f"Docling subprocess failed via {runner_python}: {exc}"],
        )
    finally:
        try:
            if "output_json" in locals():
                Path(output_json).unlink(missing_ok=True)
        except Exception:
            pass

    if not pages:
        start_page, page_count_hint = get_page_range_hint(pdf_path, page_range)
        pages = split_markdown_into_pages(markdown, page_count_hint, page_number_start=start_page)
    return ExtractionResult(
        backend_used="docling",
        pages=pages,
        markdown=markdown,
        requires_ocr=not has_usable_page_text(pages),
        notes=[],
    )


def extract_with_docling(
    pdf_path: Path,
    runner_python: str | None,
    page_range: tuple[int, int] | None,
) -> ExtractionResult | None:
    local_result = extract_with_docling_local(pdf_path, page_range)
    if local_result is not None:
        return local_result
    if runner_python:
        return extract_with_docling_subprocess(pdf_path, runner_python, page_range)
    return None


def requested_page_numbers(
    pdf_path: Path,
    page_range: tuple[int, int] | None,
) -> list[int]:
    if page_range:
        start, end = page_range
        page_count = get_pdf_page_count(pdf_path)
        if end > page_count:
            raise ValueError(
                f"Requested page range {start}-{end} exceeds PDF page count {page_count}."
            )
        return list(range(start, end + 1))
    return list(range(1, get_pdf_page_count(pdf_path) + 1))


def extract_with_unlimited_ocr(
    pdf_path: Path,
    page_range: tuple[int, int] | None,
    config: UnlimitedOcrConfig | None,
) -> ExtractionResult | None:
    if config is None or not config.configured:
        return None
    page_numbers = requested_page_numbers(pdf_path, page_range)
    try:
        results = extract_pages_with_unlimited_ocr(
            pdf_path=pdf_path,
            page_numbers=page_numbers,
            config=config,
        )
    except Exception as exc:
        return ExtractionResult(
            backend_used="unlimited-ocr",
            pages=[],
            markdown=None,
            requires_ocr=True,
            notes=[f"Unlimited-OCR failed: {type(exc).__name__}: {exc}"],
        )
    pages = [
        PageRecord(page=result.page, text=clean_text(result.text), backend="unlimited-ocr")
        for result in results
    ]
    errors = [f"page {result.page}: {result.error}" for result in results if result.error]
    return ExtractionResult(
        backend_used="unlimited-ocr",
        pages=pages,
        markdown=None,
        requires_ocr=not has_usable_page_text(pages),
        notes=errors,
    )


def text_quality_score(text: str) -> int:
    compact = "".join(char for char in text if not char.isspace())
    if not is_usable_text(text):
        return 0
    meaningful = sum(char.isalnum() for char in compact)
    return 1000 + len(compact) + meaningful


def select_unlimited_ocr_fallback_pages(
    pages: Iterable[PageRecord],
    min_chars: int,
) -> list[int]:
    selected: list[int] = []
    for page in pages:
        compact_length = len("".join(char for char in page.text if not char.isspace()))
        if not is_usable_text(page.text) or compact_length < min_chars:
            selected.append(page.page)
    return selected


def apply_unlimited_ocr_fallback(
    *,
    extraction: ExtractionResult,
    pdf_path: Path,
    page_range: tuple[int, int] | None,
    config: UnlimitedOcrConfig | None,
    min_chars: int,
) -> ExtractionResult:
    if min_chars <= 0:
        raise ValueError("Unlimited-OCR fallback minimum characters must be positive.")
    if config is None or not config.configured:
        extraction.notes.append(
            "Unlimited-OCR fallback was requested but no server URL is configured."
        )
        extraction.fallback = {
            "backend": "unlimited-ocr",
            "configured": False,
            "attempted_pages": [],
            "replaced_pages": [],
        }
        return extraction

    for page in extraction.pages:
        if not page.backend:
            page.backend = extraction.backend_used
    if extraction.pages:
        target_pages = select_unlimited_ocr_fallback_pages(extraction.pages, min_chars)
    else:
        target_pages = requested_page_numbers(pdf_path, page_range)
    if not target_pages:
        extraction.fallback = {
            "backend": "unlimited-ocr",
            "configured": True,
            "attempted_pages": [],
            "replaced_pages": [],
        }
        return extraction

    fallback_results = extract_pages_with_unlimited_ocr(
        pdf_path=pdf_path,
        page_numbers=target_pages,
        config=config,
    )
    page_map = {page.page: page for page in extraction.pages}
    replaced_pages: list[int] = []
    errors: list[str] = []
    for result in fallback_results:
        if result.error:
            errors.append(f"page {result.page}: {result.error}")
            continue
        candidate_text = clean_text(result.text)
        existing = page_map.get(result.page)
        existing_score = text_quality_score(existing.text) if existing else 0
        if text_quality_score(candidate_text) <= existing_score:
            continue
        replacement = PageRecord(
            page=result.page,
            text=candidate_text,
            backend="unlimited-ocr",
        )
        page_map[result.page] = replacement
        replaced_pages.append(result.page)

    extraction.pages = sorted(page_map.values(), key=lambda page: page.page)
    if replaced_pages:
        primary_backend = extraction.backend_used
        extraction.backend_used = f"{primary_backend}+unlimited-ocr"
        extraction.markdown = None
    extraction.requires_ocr = not has_usable_page_text(extraction.pages)
    extraction.fallback = {
        "backend": "unlimited-ocr",
        "configured": True,
        "attempted_pages": target_pages,
        "replaced_pages": replaced_pages,
        "failed_pages": [result.page for result in fallback_results if result.error],
        "min_chars": min_chars,
    }
    if errors:
        extraction.notes.append(
            "Unlimited-OCR fallback errors: " + "; ".join(errors)
        )
    return extraction


def extract_with_marker(pdf_path: Path, output_root: Path, marker_command: str, force_ocr: bool) -> ExtractionResult | None:
    marker_exe = Path(marker_command)
    if not (marker_exe.exists() or command_exists(marker_command)):
        return None

    marker_output = output_root / "_marker_tmp" / sanitize_name(pdf_path.stem)
    marker_output.mkdir(parents=True, exist_ok=True)

    command = [marker_command, str(pdf_path), "--output_dir", str(marker_output), "--output_format", "markdown"]
    if force_ocr:
        command.append("--force_ocr")
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
    except Exception as exc:
        return ExtractionResult(
            backend_used="marker",
            pages=[],
            markdown=None,
            requires_ocr=True,
            notes=[f"marker_single failed: {exc}"],
        )

    candidate_files = sorted(marker_output.rglob("*.md"))
    if not candidate_files:
        notes = ["marker_single finished but did not produce markdown."]
        if completed.stderr.strip():
            notes.append(completed.stderr.strip())
        return ExtractionResult(
            backend_used="marker",
            pages=[],
            markdown=None,
            requires_ocr=True,
            notes=notes,
        )

    markdown = clean_text(candidate_files[0].read_text(encoding="utf-8", errors="ignore"))
    pages = split_markdown_into_pages(markdown, get_pdf_page_count(pdf_path))
    return ExtractionResult(
        backend_used="marker",
        pages=pages,
        markdown=markdown,
        requires_ocr=not has_usable_page_text(pages),
        notes=[],
    )


def extract_with_best_available_backend(
    pdf_path: Path,
    requested_backend: str,
    output_root: Path,
    runner_python: str | None,
    marker_command: str,
    force_ocr: bool,
    page_range: tuple[int, int] | None,
    unlimited_ocr_config: UnlimitedOcrConfig | None = None,
) -> ExtractionResult:
    notes: list[str] = []

    if requested_backend == "pypdf":
        try:
            pages = extract_pages_with_pypdf(pdf_path, page_range)
        except ImportError as exc:
            raise RuntimeError(
                "The pypdf backend requires pypdf. Install requirements.txt first."
            ) from exc
        return ExtractionResult(
            backend_used="pypdf",
            pages=pages,
            markdown=extract_markdown_with_pymupdf4llm(pdf_path, page_range),
            requires_ocr=not has_usable_page_text(pages),
            notes=[],
        )

    if requested_backend == "pymupdf4llm":
        markdown = extract_markdown_with_pymupdf4llm(pdf_path, page_range)
        if markdown:
            start_page, page_count_hint = get_page_range_hint(pdf_path, page_range)
            pages = split_markdown_into_pages(
                markdown,
                page_count_hint,
                page_number_start=start_page,
            )
            return ExtractionResult(
                backend_used="pymupdf4llm",
                pages=pages,
                markdown=markdown,
                requires_ocr=not has_usable_page_text(pages),
                notes=[],
            )
        return ExtractionResult(
            backend_used="pymupdf4llm",
            pages=[],
            markdown=None,
            requires_ocr=True,
            notes=["pymupdf4llm is unavailable or failed on this PDF."],
        )

    if requested_backend == "docling":
        result = extract_with_docling(pdf_path, runner_python, page_range)
        if result is not None:
            return result
        return ExtractionResult(
            backend_used="docling",
            pages=[],
            markdown=None,
            requires_ocr=True,
            notes=["Docling is not installed in the current environment."],
        )

    if requested_backend == "unlimited-ocr":
        result = extract_with_unlimited_ocr(
            pdf_path,
            page_range,
            unlimited_ocr_config,
        )
        if result is not None:
            return result
        return ExtractionResult(
            backend_used="unlimited-ocr",
            pages=[],
            markdown=None,
            requires_ocr=True,
            notes=[
                "Unlimited-OCR server is not configured. Set "
                "--unlimited-ocr-server-url or UNLIMITED_OCR_SERVER_URL."
            ],
        )

    if requested_backend == "marker":
        result = extract_with_marker(pdf_path, output_root, marker_command, force_ocr)
        if result is not None:
            return result
        return ExtractionResult(
            backend_used="marker",
            pages=[],
            markdown=None,
            requires_ocr=True,
            notes=["marker_single is not available in PATH."],
        )

    try:
        pages = extract_pages_with_pypdf(pdf_path, page_range)
    except ImportError:
        pages = []
        notes.append("pypdf is not installed.")
    except ValueError:
        raise
    except Exception as exc:
        pages = []
        notes.append(f"pypdf failed: {type(exc).__name__}: {exc}")
    markdown = extract_markdown_with_pymupdf4llm(pdf_path, page_range)
    if has_usable_page_text(pages):
        return ExtractionResult(
            backend_used="pypdf",
            pages=pages,
            markdown=markdown,
            requires_ocr=False,
            notes=[],
        )

    if markdown:
        start_page, page_count_hint = get_page_range_hint(pdf_path, page_range)
        markdown_pages = split_markdown_into_pages(
            markdown,
            page_count_hint,
            page_number_start=start_page,
        )
        if has_usable_page_text(markdown_pages):
            return ExtractionResult(
                backend_used="pymupdf4llm",
                pages=markdown_pages,
                markdown=markdown,
                requires_ocr=False,
                notes=notes,
            )

    notes.append("No extractable embedded text was found with pypdf.")

    docling_result = extract_with_docling(pdf_path, runner_python, page_range)
    if docling_result is not None and has_usable_page_text(docling_result.pages):
        docling_result.notes = notes + docling_result.notes
        return docling_result
    if docling_result is not None:
        notes.extend(docling_result.notes or ["Docling did not produce text."])
    else:
        notes.append("Docling is not installed.")

    unlimited_result = extract_with_unlimited_ocr(
        pdf_path,
        page_range,
        unlimited_ocr_config,
    )
    if unlimited_result is not None and has_usable_page_text(unlimited_result.pages):
        unlimited_result.notes = notes + unlimited_result.notes
        return unlimited_result
    if unlimited_result is not None:
        notes.extend(unlimited_result.notes or ["Unlimited-OCR did not produce text."])

    marker_result = extract_with_marker(pdf_path, output_root, marker_command, force_ocr)
    if marker_result is not None and has_usable_page_text(marker_result.pages):
        marker_result.notes = notes + marker_result.notes
        return marker_result
    if marker_result is not None:
        notes.extend(marker_result.notes or ["Marker did not produce text."])
    else:
        notes.append("marker_single is not installed or not in PATH.")

    return ExtractionResult(
        backend_used="pypdf",
        pages=pages,
        markdown=markdown,
        requires_ocr=True,
        notes=notes,
    )


def convert_pdf(
    pdf_path: Path,
    output_root: Path,
    requested_backend: str,
    chunk_size: int,
    overlap: int,
    runner_python: str | None,
    marker_command: str,
    force_ocr: bool,
    page_range: tuple[int, int] | None,
    unlimited_ocr_server_url: str = "",
    unlimited_ocr_model: str = DEFAULT_UNLIMITED_OCR_MODEL,
    unlimited_ocr_fallback: bool = False,
    unlimited_ocr_min_chars: int = 80,
    unlimited_ocr_dpi: int = 300,
    unlimited_ocr_timeout: int = 1200,
) -> Path:
    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Input must be a PDF file: {pdf_path}")

    output_dir = output_root / sanitize_name(pdf_path.stem)
    output_dir.mkdir(parents=True, exist_ok=True)

    unlimited_ocr_config = make_unlimited_ocr_config(
        server_url=unlimited_ocr_server_url,
        model=unlimited_ocr_model,
        dpi=unlimited_ocr_dpi,
        timeout=unlimited_ocr_timeout,
    )

    extraction = extract_with_best_available_backend(
        pdf_path,
        requested_backend,
        output_root,
        runner_python,
        marker_command,
        force_ocr,
        page_range,
        unlimited_ocr_config,
    )
    if unlimited_ocr_fallback and requested_backend != "unlimited-ocr":
        extraction = apply_unlimited_ocr_fallback(
            extraction=extraction,
            pdf_path=pdf_path,
            page_range=page_range,
            config=unlimited_ocr_config,
            min_chars=unlimited_ocr_min_chars,
        )
    for page in extraction.pages:
        if not page.backend:
            page.backend = extraction.backend_used
    markdown_text = build_markdown(pdf_path.name, extraction.pages, extraction.markdown)
    plain_text = "\n\n".join(page.text for page in extraction.pages if page.text).strip()
    if plain_text:
        plain_text += "\n"

    page_rows = [
        {
            "source_file": pdf_path.name,
            "page": page.page,
            "char_count": len(page.text),
            "text": page.text,
            "ocr_backend": page.backend,
        }
        for page in extraction.pages
    ]

    chunks = chunk_page_text(extraction.pages, chunk_size=chunk_size, overlap=overlap)
    for chunk in chunks:
        chunk["source_file"] = pdf_path.name

    (output_dir / "document.md").write_text(markdown_text, encoding="utf-8")
    (output_dir / "document.txt").write_text(plain_text, encoding="utf-8")
    write_jsonl(output_dir / "pages.jsonl", page_rows)
    write_jsonl(output_dir / "chunks.jsonl", chunks)

    non_empty_pages = sum(1 for page in extraction.pages if page.text)
    usable_pages = sum(1 for page in extraction.pages if is_usable_text(page.text))
    manifest = {
        "source_file": pdf_path.name,
        "source_path": str(pdf_path),
        "backend_requested": requested_backend,
        "backend_used": extraction.backend_used,
        "page_count": len(extraction.pages) or get_pdf_page_count(pdf_path),
        "non_empty_pages": non_empty_pages,
        "usable_pages": usable_pages,
        "chunk_count": len(chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "requires_ocr": extraction.requires_ocr,
        "notes": extraction.notes,
        "fallback": extraction.fallback,
        "install_hints": [
            "Text PDF: pip install pymupdf4llm",
            "Scanned PDF OCR: pip install docling",
            "Long-document/problem-page OCR: run an Unlimited-OCR SGLang server and configure its URL",
            "High-accuracy OCR/markdown: install marker and make sure marker_single is in PATH",
        ],
        "runtime_options": {
            "runner_python": runner_python or "",
            "marker_command": marker_command,
            "force_ocr": force_ocr,
            "page_range": list(page_range) if page_range else [],
            "unlimited_ocr_configured": unlimited_ocr_config.configured,
            "unlimited_ocr_model": unlimited_ocr_model,
            "unlimited_ocr_fallback": unlimited_ocr_fallback,
            "unlimited_ocr_min_chars": unlimited_ocr_min_chars,
            "unlimited_ocr_dpi": unlimited_ocr_dpi,
            "unlimited_ocr_timeout": unlimited_ocr_timeout,
        },
        "outputs": {
            "markdown": str(output_dir / "document.md"),
            "text": str(output_dir / "document.txt"),
            "pages_jsonl": str(output_dir / "pages.jsonl"),
            "chunks_jsonl": str(output_dir / "chunks.jsonl"),
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return output_dir


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="+", help="PDF files to convert.")
    parser.add_argument(
        "--output-root",
        default="agent_ready",
        help="Directory where converted outputs will be written.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "pypdf", "pymupdf4llm", "docling", "unlimited-ocr", "marker"],
        default="auto",
        help="Extraction backend. 'auto' detects scanned PDFs and tries OCR backends.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1600,
        help="Target chunk size in characters for chunks.jsonl.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=200,
        help="Character overlap between neighboring chunks.",
    )
    parser.add_argument(
        "--runner-python",
        default="",
        help="Python interpreter path for running docling in another environment.",
    )
    parser.add_argument(
        "--marker-command",
        default="marker_single",
        help="Path to marker_single or command name available in PATH.",
    )
    parser.add_argument(
        "--force-ocr",
        action="store_true",
        help="Force OCR when using marker.",
    )
    parser.add_argument(
        "--page-range",
        default="",
        help="Optional page range like 1-5 for quick OCR tests or batched processing.",
    )
    parser.add_argument(
        "--unlimited-ocr-server-url",
        default="",
        help="OpenAI-compatible Unlimited-OCR server base URL; the environment variable is also supported.",
    )
    parser.add_argument(
        "--unlimited-ocr-model",
        default=DEFAULT_UNLIMITED_OCR_MODEL,
        help="Model name exposed by the Unlimited-OCR server.",
    )
    parser.add_argument(
        "--unlimited-ocr-fallback",
        action="store_true",
        help="Retry unusable or low-text pages with Unlimited-OCR and keep only better results.",
    )
    parser.add_argument("--unlimited-ocr-min-chars", type=int, default=80)
    parser.add_argument("--unlimited-ocr-dpi", type=int, default=300)
    parser.add_argument("--unlimited-ocr-timeout", type=int, default=1200)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.chunk_size <= 0:
        raise SystemExit("--chunk-size must be positive.")
    if args.overlap < 0:
        raise SystemExit("--overlap must be non-negative.")
    if args.overlap >= args.chunk_size:
        raise SystemExit("--overlap must be smaller than --chunk-size.")
    if args.unlimited_ocr_min_chars <= 0:
        raise SystemExit("--unlimited-ocr-min-chars must be positive.")
    if args.unlimited_ocr_dpi <= 0:
        raise SystemExit("--unlimited-ocr-dpi must be positive.")
    if args.unlimited_ocr_timeout <= 0:
        raise SystemExit("--unlimited-ocr-timeout must be positive.")

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    page_range = parse_page_range_arg(args.page_range)

    converted_dirs = []
    for pdf in args.pdfs:
        converted_dirs.append(
            convert_pdf(
                pdf_path=Path(pdf),
                output_root=output_root,
                requested_backend=args.backend,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                runner_python=args.runner_python or None,
                marker_command=args.marker_command,
                force_ocr=args.force_ocr,
                page_range=page_range,
                unlimited_ocr_server_url=args.unlimited_ocr_server_url,
                unlimited_ocr_model=args.unlimited_ocr_model,
                unlimited_ocr_fallback=args.unlimited_ocr_fallback,
                unlimited_ocr_min_chars=args.unlimited_ocr_min_chars,
                unlimited_ocr_dpi=args.unlimited_ocr_dpi,
                unlimited_ocr_timeout=args.unlimited_ocr_timeout,
            )
        )

    print("Converted PDFs:")
    for converted_dir in converted_dirs:
        print(f"- {converted_dir}")
        manifest = json.loads((converted_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["requires_ocr"]:
            print(f"  warning: {manifest['source_file']} still needs an OCR-capable backend.")
            for note in manifest["notes"]:
                print(f"  note: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
