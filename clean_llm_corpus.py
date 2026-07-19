#!/usr/bin/env python
"""Clean the merged corpus for continued pretraining."""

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


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 2)


def is_noise_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if stripped in {"-", "---", "----", "-----", "------", "续表", "<!-- formula-not-decoded -->"}:
        return True
    if stripped == "## 电路设计、仿真与PCB设计":
        return True
    if re.fullmatch(r"\([a-zA-Z]\)", stripped):
        return True
    if re.fullmatch(r"图\d+[.-]\d+.*", stripped):
        return True
    if re.fullmatch(r"表\d+[.-]\d+.*", stripped):
        return True
    if re.fullmatch(r"[|:\- ]+", stripped):
        return True
    return False


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if is_noise_line(line):
            continue
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", "\n", text)
    return text.strip()


def quality_flags(text: str) -> list[str]:
    flags = []
    if len(text) < 80:
        flags.append("short_segment")
    if "图" in text or "表" in text:
        flags.append("contains_reference_mentions")
    if "|" in text:
        flags.append("contains_table_like_text")
    return flags


def rechunk_pages(pages: list[dict], chunk_size: int = 1400, overlap: int = 180) -> list[dict]:
    chunks: list[dict] = []
    chunk_index = 1
    step = max(1, chunk_size - overlap)

    for page in pages:
        text = page["text"]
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
                if best_break > start + max(160, chunk_size // 3):
                    end = best_break + 1

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "id": f"{page['source_file']}#clean-chunk-{chunk_index:05d}",
                        "source_file": page["source_file"],
                        "page_start": page["page"],
                        "page_end": page["page"],
                        "language": page["language"],
                        "domain": page["domain"],
                        "dataset_type": "continued_pretraining_cleaned",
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

    return chunks


def clean_corpus(
    input_root: Path,
    output_root: Path,
    domain: str = "",
    language: str = "",
    chunk_size: int = 1400,
    overlap: int = 180,
) -> Path:
    """Clean and rechunk a corpus bundle, returning its output directory."""
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    required_files = ("documents.jsonl", "pages.jsonl")
    missing = [name for name in required_files if not (input_root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Corpus input is incomplete at {input_root}; missing: {', '.join(missing)}"
        )

    output_root.mkdir(parents=True, exist_ok=True)
    corpus_name = input_root.name
    source_file = f"{corpus_name.removesuffix('_corpus')}.pdf" if corpus_name.endswith("_corpus") else f"{corpus_name}.pdf"
    documents = read_jsonl(input_root / "documents.jsonl")
    if documents and documents[0].get("source_file"):
        source_file = documents[0]["source_file"]

    pages = read_jsonl(input_root / "pages.jsonl")
    resolved_language = language or (pages[0].get("language") if pages else "und")
    resolved_domain = domain or (pages[0].get("domain") if pages else "general_pdf")
    cleaned_pages: list[dict] = []
    for row in pages:
        text = normalize_text(row["text"])
        if not text:
            continue
        cleaned_pages.append(
            {
                **row,
                "language": language or row.get("language", resolved_language),
                "domain": domain or row.get("domain", resolved_domain),
                "text": text,
                "char_count": len(text),
                "token_estimate": estimate_tokens(text),
                "quality_flags": quality_flags(text),
            }
        )

    cleaned_document_text = "\n\n".join(row["text"] for row in cleaned_pages).strip()
    if cleaned_document_text:
        cleaned_document_text += "\n"
    cleaned_document = {
        "id": f"{corpus_name}_clean",
        "source_file": source_file,
        "language": resolved_language,
        "domain": resolved_domain,
        "dataset_type": "continued_pretraining_cleaned",
        "text": cleaned_document_text.strip(),
        "char_count": len(cleaned_document_text.strip()),
        "token_estimate": estimate_tokens(cleaned_document_text.strip()),
        "license": "unknown_review_required",
        "cleaning_rules": [
            "Removed repeated page headers.",
            "Removed figure/table caption lines and placeholder artifacts.",
            "Removed isolated (a)/(b) marker lines and separator-only lines.",
            "Preserved informative body text, headings, procedures, and useful tables.",
        ],
    }

    cleaned_chunks = rechunk_pages(
        cleaned_pages,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    (output_root / "document.md").write_text(cleaned_document_text, encoding="utf-8")
    write_jsonl(output_root / "documents.jsonl", [cleaned_document])
    write_jsonl(output_root / "pages.jsonl", cleaned_pages)
    write_jsonl(output_root / "chunks.jsonl", cleaned_chunks)

    corpus_card = {
        "name": f"{corpus_name}_clean",
        "source": str(input_root),
        "recommended_use": "continued pretraining, domain adaptation, retrieval indexing",
        "language": resolved_language,
        "domain": resolved_domain,
        "page_count": len(cleaned_pages),
        "chunk_count": len(cleaned_chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "license": "unknown_review_required",
        "cleaning_summary": cleaned_document["cleaning_rules"],
    }
    (output_root / "corpus_card.json").write_text(
        json.dumps(corpus_card, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_root


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default="llm_corpus/current2_corpus", help="Merged corpus directory.")
    parser.add_argument("--output-root", default="llm_corpus/current2_corpus_clean", help="Cleaned corpus directory.")
    parser.add_argument("--domain", default="", help="Override domain tag for cleaned records.")
    parser.add_argument("--language", default="", help="Override language tag for cleaned records.")
    parser.add_argument("--chunk-size", type=int, default=1400)
    parser.add_argument("--overlap", type=int, default=180)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    output_root = clean_corpus(
        input_root=Path(args.input_root),
        output_root=Path(args.output_root),
        domain=args.domain,
        language=args.language,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    print(f"Built cleaned corpus at: {output_root}")
    corpus_card = json.loads((output_root / "corpus_card.json").read_text(encoding="utf-8"))
    print(f"Pages: {corpus_card['page_count']}")
    print(f"Chunks: {corpus_card['chunk_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
