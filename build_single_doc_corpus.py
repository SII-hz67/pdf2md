#!/usr/bin/env python
"""Build an LLM-friendly corpus bundle from a single converted PDF directory."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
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
    return max(1, len(text) // 2)


def quality_flags(text: str) -> list[str]:
    flags: list[str] = []
    if len(text) < 80:
        flags.append("short_segment")
    if "图" in text or "表" in text:
        flags.append("contains_reference_mentions")
    return flags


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
                        "quality_flags": quality_flags(chunk_text),
                        "license": page["license"],
                    }
                )
                chunk_index += 1

            if end >= text_len:
                break
            start += step
    return rows


def build_corpus(
    input_dir: Path,
    output_root: Path,
    domain: str = "general_pdf",
    language: str = "und",
    chunk_size: int = 1600,
    overlap: int = 200,
) -> Path:
    """Build a corpus bundle and return its output directory."""
    input_dir = input_dir.resolve()
    output_root = output_root.resolve()
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    required_files = ("manifest.json", "pages.jsonl", "document.md")
    missing = [name for name in required_files if not (input_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Converted input is incomplete at {input_dir}; missing: {', '.join(missing)}"
        )

    output_root.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    pages_rows = read_jsonl(input_dir / "pages.jsonl")
    markdown = normalize_text((input_dir / "document.md").read_text(encoding="utf-8"))

    merged_pages: list[dict] = []
    for row in pages_rows:
        text = normalize_text(row.get("text", ""))
        if not text:
            continue
        merged_pages.append(
            {
                "id": f"{manifest['source_file']}#page-{row['page']:04d}",
                "source_file": manifest["source_file"],
                "page": row["page"],
                "language": language,
                "domain": domain,
                "text": text,
                "char_count": len(text),
                "token_estimate": estimate_tokens(text),
                "quality_flags": quality_flags(text),
                "license": "unknown_review_required",
            }
        )

    merged_pages.sort(key=lambda item: item["page"])
    merged_chunks = make_chunks_from_pages(
        merged_pages,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    document_text = markdown if markdown else "\n\n".join(row["text"] for row in merged_pages)
    document = {
        "id": input_dir.name,
        "source_file": manifest["source_file"],
        "language": language,
        "domain": domain,
        "dataset_type": "continued_pretraining",
        "text": document_text,
        "char_count": len(document_text),
        "token_estimate": estimate_tokens(document_text),
        "license": "unknown_review_required",
        "source_manifest": manifest,
    }

    (output_root / "document.md").write_text(document_text, encoding="utf-8")
    write_jsonl(output_root / "documents.jsonl", [document])
    write_jsonl(output_root / "pages.jsonl", merged_pages)
    write_jsonl(output_root / "chunks.jsonl", merged_chunks)

    corpus_card = {
        "name": f"{input_dir.name}_llm_corpus",
        "description": f"Corpus built from {manifest['source_file']}.",
        "recommended_use": "continued pretraining, RAG indexing, domain adaptation",
        "not_recommended_use": "instruction tuning without manual QA annotation",
        "language": language,
        "domain": domain,
        "document_count": 1,
        "page_count": len(merged_pages),
        "chunk_count": len(merged_chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "license": "unknown_review_required",
    }
    (output_root / "corpus_card.json").write_text(
        json.dumps(corpus_card, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_root


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Converted PDF directory like agent_ready/current1.")
    parser.add_argument("--output-root", required=True, help="Output corpus directory.")
    parser.add_argument("--domain", default="electronics_pcb", help="Domain tag for the corpus.")
    parser.add_argument("--language", default="zh", help="Language tag for the corpus.")
    parser.add_argument("--chunk-size", type=int, default=1600)
    parser.add_argument("--overlap", type=int, default=200)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    output_root = build_corpus(
        input_dir=Path(args.input_dir),
        output_root=Path(args.output_root),
        domain=args.domain,
        language=args.language,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    print(f"Built corpus at: {output_root}")
    corpus_card = json.loads((output_root / "corpus_card.json").read_text(encoding="utf-8"))
    print(f"Pages: {corpus_card['page_count']}")
    print(f"Chunks: {corpus_card['chunk_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
