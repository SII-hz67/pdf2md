#!/usr/bin/env python
"""Convert an academic paper PDF to readable Markdown with one command.

The pipeline is document-agnostic:

1. Docling extracts the document tree in reading order.
2. Docling's CodeFormula model recognizes display formulas as LaTeX.
3. Picture blocks are cropped from the source PDF and embedded.
4. Generic inline-math and epigraph post-processing is applied.
5. Deterministic QA reports any unresolved formula or asset mismatch.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_paper_readable_md import build_readable_document
from export_docling_layout_blocks import collect_blocks
from pdf_to_agent import parse_page_range_arg, sanitize_name


ROOT = Path(__file__).resolve().parent
FORMULA_MODEL_FOLDER = "docling-project--CodeFormulaV2"
MANAGED_FILES = {
    "document.md",
    "source_document.md",
    "layout_blocks.jsonl",
    "paper_pipeline.json",
    "qa_report.md",
    "qa_report.json",
    "figure_contact_sheet.png",
    "效果总览.md",
}
MANAGED_DIRECTORIES = {"assets"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_output_dir(pdf_path: Path, output_root: Path, force: bool) -> Path:
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = (output_root / sanitize_name(pdf_path.stem)).resolve()
    if output_dir.parent != output_root:
        raise RuntimeError(f"Unsafe output directory: {output_dir}")
    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise RuntimeError(f"Output already exists: {output_dir}. Use --force to replace managed files.")
    if force and output_dir.exists():
        for name in MANAGED_FILES:
            path = output_dir / name
            if path.is_file() or path.is_symlink():
                path.unlink()
        for name in MANAGED_DIRECTORIES:
            path = output_dir / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.is_symlink():
                path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def formula_model_available(artifacts_path: Path) -> bool:
    model_dir = artifacts_path / FORMULA_MODEL_FOLDER
    if not model_dir.is_dir():
        return False
    required_markers = ("config.json", "preprocessor_config.json")
    return any((model_dir / marker).exists() for marker in required_markers)


def resolve_formula_mode(mode: str, artifacts_path: Path) -> tuple[bool, list[str]]:
    available = formula_model_available(artifacts_path)
    if mode == "off":
        return False, ["Formula enrichment was explicitly disabled."]
    if available:
        return True, []
    install_command = (
        r".\.venv\Scripts\docling-tools.exe models download "
        r"-o .\.docling-models code_formula"
    )
    if mode == "required":
        raise RuntimeError(
            "Docling CodeFormulaV2 is required but is not installed under "
            f"{artifacts_path}. Install it once with: {install_command}"
        )
    return False, [
        "CodeFormulaV2 is unavailable; formulas will be detected but left for QA review.",
        f"Install command: {install_command}",
    ]


def source_has_usable_text(
    pdf_path: Path,
    page_range: tuple[int, int] | None,
    sample_pages: int = 3,
) -> bool:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    start = (page_range[0] - 1) if page_range else 0
    end = min(page_range[1] if page_range else len(reader.pages), len(reader.pages))
    indexes = list(range(start, min(end, start + sample_pages)))
    if not indexes:
        return False
    compact_lengths: list[int] = []
    for index in indexes:
        text = reader.pages[index].extract_text() or ""
        compact_lengths.append(len("".join(text.split())))
    return sum(compact_lengths) >= 600 and max(compact_lengths) >= 200


def resolve_ocr_mode(
    mode: str,
    pdf_path: Path,
    page_range: tuple[int, int] | None,
) -> tuple[bool, str]:
    if mode == "on":
        return True, "forced_on"
    if mode == "off":
        return False, "forced_off"
    usable_text = source_has_usable_text(pdf_path, page_range)
    return (not usable_text), ("scan_or_weak_text" if not usable_text else "usable_text_layer")


def build_converter(
    artifacts_path: Path,
    formula_enrichment: bool,
    do_ocr: bool,
) -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(artifacts_path=artifacts_path)
    options.do_formula_enrichment = formula_enrichment
    options.do_ocr = do_ocr
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def convert_document(
    converter: Any,
    pdf_path: Path,
    page_range: tuple[int, int] | None,
) -> Any:
    """Call Docling without an invalid null page-range argument."""

    if page_range is None:
        return converter.convert(pdf_path)
    return converter.convert(pdf_path, page_range=page_range)


def plan_page_batches(
    total_pages: int,
    page_range: tuple[int, int] | None,
    batch_size: int,
) -> list[tuple[int, int]]:
    """Split the requested physical pages into bounded Docling runs."""

    if total_pages < 1:
        raise ValueError("PDF has no pages")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    start, end = page_range or (1, total_pages)
    if start < 1 or end < start or end > total_pages:
        raise ValueError(f"Invalid page range {start}-{end} for {total_pages} pages")
    return [
        (batch_start, min(batch_start + batch_size - 1, end))
        for batch_start in range(start, end + 1, batch_size)
    ]


def run_paper_pipeline(
    *,
    pdf_path: Path,
    output_root: Path,
    page_range: tuple[int, int] | None = None,
    artifacts_path: Path = ROOT / ".docling-models",
    formula_mode: str = "required",
    ocr_mode: str = "auto",
    image_scale: float = 2.5,
    batch_size: int = 12,
    force: bool = False,
) -> Path:
    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if image_scale <= 0:
        raise ValueError("image scale must be positive")
    artifacts_path = artifacts_path.resolve()
    if not artifacts_path.is_dir():
        raise FileNotFoundError(f"Docling model directory not found: {artifacts_path}")
    from pypdf import PdfReader

    total_pages = len(PdfReader(str(pdf_path)).pages)
    page_batches = plan_page_batches(total_pages, page_range, batch_size)

    output_dir = prepare_output_dir(pdf_path, output_root, force)
    formula_enabled, warnings = resolve_formula_mode(formula_mode, artifacts_path)
    ocr_enabled, ocr_reason = resolve_ocr_mode(ocr_mode, pdf_path, page_range)
    manifest = {
        "status": "running",
        "started_at": utc_now(),
        "completed_at": None,
        "source_path": str(pdf_path),
        "output_dir": str(output_dir),
        "options": {
            "page_range": list(page_range) if page_range else [],
            "artifacts_path": str(artifacts_path),
            "formula_mode": formula_mode,
            "formula_enrichment": formula_enabled,
            "ocr_mode": ocr_mode,
            "ocr_enabled": ocr_enabled,
            "ocr_reason": ocr_reason,
            "image_scale": image_scale,
            "batch_size": batch_size,
            "page_batches": [list(batch) for batch in page_batches],
        },
        "warnings": warnings,
    }
    manifest_path = output_dir / "paper_pipeline.json"
    write_json(manifest_path, manifest)

    try:
        converter = build_converter(artifacts_path, formula_enabled, ocr_enabled)
        markdown_parts: list[str] = []
        layout_rows: list[dict[str, Any]] = []
        sequence_no = 0
        for batch_index, batch in enumerate(page_batches, start=1):
            print(
                f"Docling batch {batch_index}/{len(page_batches)}: pages {batch[0]}-{batch[1]}",
                file=sys.stderr,
                flush=True,
            )
            result = convert_document(converter, pdf_path, batch)
            document = result.document
            markdown_parts.append(document.export_to_markdown().strip())
            batch_rows = collect_blocks(document, pdf_path.name, [], [])
            for row in batch_rows:
                sequence_no += 1
                row["sequence_no"] = sequence_no
            layout_rows.extend(batch_rows)
            del document, result
            gc.collect()

        base_markdown = "\n\n".join(part for part in markdown_parts if part)
        (output_dir / "source_document.md").write_text(base_markdown, encoding="utf-8")
        write_jsonl(output_dir / "layout_blocks.jsonl", layout_rows)
        stats = build_readable_document(
            pdf_path=pdf_path,
            base_markdown=base_markdown,
            layout_rows=layout_rows,
            output_dir=output_dir,
            scale=image_scale,
            page_range=page_range,
        )
        qa = json.loads((output_dir / "qa_report.json").read_text(encoding="utf-8"))
        manifest.update(
            {
                "status": "completed" if qa["status"] == "PASS" else "completed_with_review",
                "completed_at": utc_now(),
                "layout_blocks": len(layout_rows),
                "stats": asdict(stats),
                "qa_status": qa["status"],
            }
        )
        if qa["status"] != "PASS":
            manifest["warnings"].append("QA requested review; see qa_report.md.")
        write_json(manifest_path, manifest)
        return output_dir
    except Exception as exc:
        manifest.update(
            {
                "status": "failed",
                "completed_at": utc_now(),
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
        )
        write_json(manifest_path, manifest)
        raise


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "output" / "papers")
    parser.add_argument("--page-range", default="", help="Physical PDF pages, e.g. 1-6.")
    parser.add_argument("--artifacts-path", type=Path, default=ROOT / ".docling-models")
    parser.add_argument(
        "--formula-mode",
        choices=("required", "auto", "off"),
        default="required",
        help="required fails if CodeFormulaV2 is missing; auto continues with QA warnings.",
    )
    parser.add_argument(
        "--ocr-mode",
        choices=("auto", "on", "off"),
        default="auto",
        help="auto skips OCR when the PDF already has a usable text layer.",
    )
    parser.add_argument("--image-scale", type=float, default=2.5)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=12,
        help="Maximum physical PDF pages per Docling conversion run.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        output_dir = run_paper_pipeline(
            pdf_path=args.pdf,
            output_root=args.output_root,
            page_range=parse_page_range_arg(args.page_range),
            artifacts_path=args.artifacts_path,
            formula_mode=args.formula_mode,
            ocr_mode=args.ocr_mode,
            image_scale=args.image_scale,
            batch_size=args.batch_size,
            force=args.force,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Output: {output_dir}")
    print(f"Markdown: {output_dir / 'document.md'}")
    print(f"QA: {output_dir / 'qa_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
