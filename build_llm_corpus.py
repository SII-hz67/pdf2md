#!/usr/bin/env python
"""Merge OCR batches into an LLM-friendly corpus bundle."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pdf_to_agent import is_usable_text


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("<!-- image -->", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 2) if text else 0


def corpus_quality_flags(text: str) -> list[str]:
    flags: list[str] = []
    if "<!-- image -->" in text:
        flags.append("contains_image_placeholders")
    if len(text) < 80:
        flags.append("short_segment")
    if "图" in text:
        flags.append("contains_figure_references")
    return flags


def make_corpus_page(*, row: dict, source_file: str, domain: str) -> dict:
    """Preserve every physical page, including image-only and blank pages."""
    raw_text = row.get("text", "")
    text = normalize_text(raw_text)
    page_number = int(row["page"])
    return {
        "id": f"{source_file}#page-{page_number:04d}",
        "source_file": source_file,
        "page": page_number,
        "language": "zh",
        "domain": domain,
        "text": text,
        "char_count": len(text),
        "token_estimate": estimate_tokens(text),
        "quality_flags": corpus_quality_flags(raw_text),
        "ocr_backend": row.get("ocr_backend", ""),
        "license": "unknown_review_required",
    }


def make_chunks_from_pages(pages: list[dict], chunk_size: int = 1600, overlap: int = 200) -> list[dict]:
    rows: list[dict] = []
    chunk_index = 1
    step = max(1, chunk_size - overlap)

    for page in pages:
        text = page["text"].strip()
        if not text:
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(text_len, start + chunk_size)
            if end < text_len:
                paragraph_break = text.rfind("\n\n", start, end)
                sentence_break = max(text.rfind(char, start, end) for char in ".!?;。！？；")
                best_break = max(paragraph_break, sentence_break)
                if best_break > start + max(200, chunk_size // 3):
                    end = best_break + 1

            chunk_text = text[start:end].strip()
            if chunk_text:
                rows.append(
                    {
                        "id": f"{page['source_file']}#chunk-{chunk_index:05d}",
                        "source_file": page["source_file"],
                        "page_start": page["page"],
                        "page_end": page["page"],
                        "language": page["language"],
                        "domain": page["domain"],
                        "dataset_type": "continued_pretraining",
                        "text": chunk_text,
                        "char_count": len(chunk_text),
                        "token_estimate": estimate_tokens(chunk_text),
                        "quality_flags": corpus_quality_flags(chunk_text),
                        "ocr_backend": page.get("ocr_backend", ""),
                        "license": page["license"],
                    }
                )
                chunk_index += 1

            if end >= text_len:
                break
            start += step

    return rows


def batch_sort_key(path: Path) -> int:
    match = re.search(r"_p(\d+)_", path.name)
    return int(match.group(1)) if match else 0


def find_converted_doc_dir(batch_dir: Path) -> Path | None:
    current2_dir = batch_dir / "current2"
    if (current2_dir / "manifest.json").exists():
        return current2_dir

    candidates = sorted(
        child for child in batch_dir.iterdir()
        if child.is_dir() and (child / "manifest.json").exists()
    )
    return candidates[0] if candidates else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", default="agent_ready_batches", help="OCR batch root directory.")
    parser.add_argument("--prefix", default="current2_p", help="Batch directory prefix to merge.")
    parser.add_argument("--output-root", default="llm_corpus/current2_corpus", help="Merged corpus output directory.")
    parser.add_argument("--document-id", default="", help="Document id for the merged corpus.")
    parser.add_argument("--source-file", default="", help="Source file name for the merged corpus.")
    parser.add_argument("--domain", default="electronics_pcb", help="Domain tag for the corpus.")
    parser.add_argument(
        "--description",
        default="Merged OCR corpus from scanned PDF batches.",
        help="Description written to corpus_card.json.",
    )
    args = parser.parse_args()

    batch_root = Path(args.batch_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    batch_dirs = sorted(
        [path for path in batch_root.iterdir() if path.is_dir() and path.name.startswith(args.prefix)],
        key=batch_sort_key,
    )
    if not batch_dirs:
        raise SystemExit(f"No batch directories found under {batch_root} with prefix {args.prefix!r}.")

    merged_pages: list[dict] = []
    merged_markdown_parts: list[str] = []
    source_batches: list[dict] = []
    source_files: list[str] = []

    for batch_dir in batch_dirs:
        doc_dir = find_converted_doc_dir(batch_dir)
        if doc_dir is None:
            continue
        manifest_path = doc_dir / "manifest.json"
        pages_path = doc_dir / "pages.jsonl"
        markdown_path = doc_dir / "document.md"
        if not manifest_path.exists():
            continue

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("source_file"):
            source_files.append(manifest["source_file"])
        source_batches.append(
            {
                "batch_dir": str(batch_dir),
                "page_range": manifest.get("runtime_options", {}).get("page_range", []),
                "page_count": manifest.get("page_count", 0),
                "chunk_count": manifest.get("chunk_count", 0),
            }
        )

        markdown = normalize_text(markdown_path.read_text(encoding="utf-8"))
        if markdown:
            merged_markdown_parts.append(markdown)

        for row in read_jsonl(pages_path):
            merged_pages.append(
                make_corpus_page(
                    row=row,
                    source_file=manifest["source_file"],
                    domain=args.domain,
                )
            )

    merged_pages.sort(key=lambda item: item["page"])
    merged_chunks = make_chunks_from_pages(merged_pages)

    merged_markdown = "\n\n".join(part for part in merged_markdown_parts if part).strip() + "\n"
    source_file = args.source_file or (source_files[0] if source_files else f"{output_root.name}.pdf")
    document_id = args.document_id or output_root.name.removesuffix("_corpus")
    page_number_counts: dict[int, int] = {}
    for page in merged_pages:
        page_number = int(page["page"])
        page_number_counts[page_number] = page_number_counts.get(page_number, 0) + 1
    duplicate_pages = sorted(page for page, count in page_number_counts.items() if count > 1)
    batch_ranges = [
        batch["page_range"]
        for batch in source_batches
        if len(batch.get("page_range", [])) == 2
    ]
    if batch_ranges:
        expected_start = min(int(page_range[0]) for page_range in batch_ranges)
        expected_end = max(int(page_range[1]) for page_range in batch_ranges)
    elif merged_pages:
        expected_start = min(int(page["page"]) for page in merged_pages)
        expected_end = max(int(page["page"]) for page in merged_pages)
    else:
        expected_start = 0
        expected_end = 0
    expected_page_numbers = set(range(expected_start, expected_end + 1)) if expected_start else set()
    missing_pages = sorted(expected_page_numbers - set(page_number_counts))
    non_empty_pages = sum(1 for page in merged_pages if page["text"])
    usable_pages = sum(1 for page in merged_pages if is_usable_text(page["text"]))
    merged_document = {
        "id": document_id,
        "source_file": source_file,
        "language": "zh",
        "domain": args.domain,
        "dataset_type": "continued_pretraining",
        "text": normalize_text(merged_markdown),
        "char_count": len(normalize_text(merged_markdown)),
        "token_estimate": estimate_tokens(normalize_text(merged_markdown)),
        "license": "unknown_review_required",
        "source_batches": source_batches,
    }

    (output_root / "document.md").write_text(merged_markdown, encoding="utf-8")
    write_jsonl(output_root / "documents.jsonl", [merged_document])
    write_jsonl(output_root / "pages.jsonl", merged_pages)
    write_jsonl(output_root / "chunks.jsonl", merged_chunks)

    corpus_card = {
        "name": f"{document_id}_llm_corpus",
        "description": args.description,
        "recommended_use": "continued pretraining, RAG indexing, domain adaptation",
        "not_recommended_use": "instruction tuning without manual QA annotation",
        "language": "zh",
        "domain": args.domain,
        "document_count": 1,
        "page_count": len(merged_pages),
        "expected_page_count": len(expected_page_numbers),
        "non_empty_page_count": non_empty_pages,
        "usable_page_count": usable_pages,
        "empty_page_count": len(merged_pages) - non_empty_pages,
        "missing_pages": missing_pages,
        "duplicate_pages": duplicate_pages,
        "chunk_count": len(merged_chunks),
        "license": "unknown_review_required",
        "notes": [
            "OCR source from docling batch conversion.",
            "Image placeholders were removed during normalization.",
            "Figure references were preserved because they may carry semantic context.",
        ],
    }
    (output_root / "corpus_card.json").write_text(
        json.dumps(corpus_card, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "source_file": source_file,
        "source_path": "",
        "backend_requested": "docling_batches",
        "backend_used": "docling",
        "page_count": len(expected_page_numbers) or len(merged_pages),
        "non_empty_pages": non_empty_pages,
        "usable_pages": usable_pages,
        "chunk_count": len(merged_chunks),
        "requires_ocr": False,
        "notes": ["Merged from physical-page-aware Docling batches."],
        "runtime_options": {
            "page_range": [expected_start, expected_end] if expected_start else [],
        },
        "source_batches": source_batches,
        "merge_quality": {
            "missing_pages": missing_pages,
            "duplicate_pages": duplicate_pages,
        },
        "outputs": {
            "markdown": str(output_root / "document.md"),
            "pages_jsonl": str(output_root / "pages.jsonl"),
            "chunks_jsonl": str(output_root / "chunks.jsonl"),
        },
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Built corpus at: {output_root}")
    print(f"Pages: {len(merged_pages)}")
    print(f"Chunks: {len(merged_chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
