#!/usr/bin/env python
"""Run the PDF-to-Markdown and corpus pipeline with one command."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_single_doc_corpus import build_corpus
from clean_llm_corpus import clean_corpus
from pdf_to_agent import convert_pdf, parse_page_range_arg, sanitize_name
from qa_report import generate_qa_report
from visual_qa import generate_visual_qa
from unlimited_ocr_backend import (
    DEFAULT_MODEL as DEFAULT_UNLIMITED_OCR_MODEL,
    make_config as make_unlimited_ocr_config,
)


PIPELINE_VERSION = 1
STAGE_ORDER = {"extract": 1, "corpus": 2, "clean": 3}
MANAGED_FILES = {
    "document.md",
    "document.txt",
    "pages.jsonl",
    "chunks.jsonl",
    "manifest.json",
    "pipeline_manifest.json",
    "qa_report.md",
    "qa_report.json",
    "visual_qa.json",
}
MANAGED_DIRECTORIES = {"corpus", "corpus_clean", "qa_assets"}


class PipelineError(RuntimeError):
    """Raised when a pipeline stage completes without a usable result."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_chunking(chunk_size: int, overlap: int, label: str) -> None:
    if chunk_size <= 0:
        raise ValueError(f"{label} chunk size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"{label} overlap must be non-negative and smaller than its chunk size"
        )


def prepare_job_directory(pdf_path: Path, output_root: Path, force: bool) -> Path:
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    job_dir = (output_root / sanitize_name(pdf_path.stem)).resolve()
    if job_dir.parent != output_root:
        raise PipelineError(f"Unsafe output directory resolved for {pdf_path.name}: {job_dir}")

    if job_dir.exists() and any(job_dir.iterdir()) and not force:
        raise PipelineError(
            f"Output already exists: {job_dir}. Use --force to overwrite pipeline-managed files."
        )

    if force and job_dir.exists():
        for name in MANAGED_FILES:
            path = job_dir / name
            if path.is_file() or path.is_symlink():
                path.unlink()
        for name in MANAGED_DIRECTORIES:
            path = job_dir / name
            if path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)

    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


def stage_is_enabled(stop_after: str, stage: str) -> bool:
    return STAGE_ORDER[stage] <= STAGE_ORDER[stop_after]


def run_pipeline(
    *,
    pdf_path: Path,
    output_root: Path,
    backend: str = "auto",
    page_range: tuple[int, int] | None = None,
    language: str = "und",
    domain: str = "general_pdf",
    chunk_size: int = 1600,
    overlap: int = 200,
    clean_chunk_size: int = 1400,
    clean_overlap: int = 180,
    runner_python: str | None = None,
    marker_command: str = "marker_single",
    force_ocr: bool = False,
    unlimited_ocr_server_url: str = "",
    unlimited_ocr_model: str = DEFAULT_UNLIMITED_OCR_MODEL,
    unlimited_ocr_fallback: bool = False,
    unlimited_ocr_min_chars: int = 80,
    unlimited_ocr_dpi: int = 300,
    unlimited_ocr_timeout: int = 1200,
    stop_after: str = "clean",
    allow_empty: bool = False,
    run_visual_qa: bool = False,
    visual_sample_limit: int = 12,
    visual_scale: float = 1.4,
    force: bool = False,
) -> Path:
    """Run the requested stages and return the stable document output directory."""
    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Input must be a PDF file: {pdf_path}")
    if stop_after not in STAGE_ORDER:
        raise ValueError(f"Unknown stop stage: {stop_after}")
    validate_chunking(chunk_size, overlap, "Extraction/corpus")
    validate_chunking(clean_chunk_size, clean_overlap, "Clean corpus")
    if run_visual_qa and visual_sample_limit <= 0:
        raise ValueError("visual_sample_limit must be positive")
    if run_visual_qa and visual_scale <= 0:
        raise ValueError("visual_scale must be positive")
    if unlimited_ocr_min_chars <= 0:
        raise ValueError("unlimited_ocr_min_chars must be positive")
    if unlimited_ocr_dpi <= 0:
        raise ValueError("unlimited_ocr_dpi must be positive")
    if unlimited_ocr_timeout <= 0:
        raise ValueError("unlimited_ocr_timeout must be positive")
    unlimited_ocr_configured = make_unlimited_ocr_config(
        server_url=unlimited_ocr_server_url,
        model=unlimited_ocr_model,
        dpi=unlimited_ocr_dpi,
        timeout=unlimited_ocr_timeout,
    ).configured

    output_root = output_root.resolve()
    job_dir = prepare_job_directory(pdf_path, output_root, force)
    manifest_path = job_dir / "pipeline_manifest.json"
    manifest: dict[str, Any] = {
        "pipeline_version": PIPELINE_VERSION,
        "status": "running",
        "started_at": utc_now(),
        "completed_at": None,
        "source_file": pdf_path.name,
        "source_path": str(pdf_path),
        "output_dir": str(job_dir),
        "options": {
            "backend": backend,
            "page_range": list(page_range) if page_range else [],
            "language": language,
            "domain": domain,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "clean_chunk_size": clean_chunk_size,
            "clean_overlap": clean_overlap,
            "runner_python": runner_python or "",
            "marker_command": marker_command,
            "force_ocr": force_ocr,
            "unlimited_ocr_configured": unlimited_ocr_configured,
            "unlimited_ocr_model": unlimited_ocr_model,
            "unlimited_ocr_fallback": unlimited_ocr_fallback,
            "unlimited_ocr_min_chars": unlimited_ocr_min_chars,
            "unlimited_ocr_dpi": unlimited_ocr_dpi,
            "unlimited_ocr_timeout": unlimited_ocr_timeout,
            "stop_after": stop_after,
            "allow_empty": allow_empty,
            "visual_qa": run_visual_qa,
            "visual_sample_limit": visual_sample_limit,
            "visual_scale": visual_scale,
        },
        "steps": {
            "extract": {"status": "pending"},
            "qa": {"status": "pending"},
            "visual_qa": {"status": "pending" if run_visual_qa else "skipped"},
            "corpus": {"status": "pending" if stage_is_enabled(stop_after, "corpus") else "skipped"},
            "clean": {"status": "pending" if stage_is_enabled(stop_after, "clean") else "skipped"},
        },
        "outputs": {},
        "warnings": [],
    }
    write_json(manifest_path, manifest)

    try:
        converted_dir = convert_pdf(
            pdf_path=pdf_path,
            output_root=output_root,
            requested_backend=backend,
            chunk_size=chunk_size,
            overlap=overlap,
            runner_python=runner_python,
            marker_command=marker_command,
            force_ocr=force_ocr,
            page_range=page_range,
            unlimited_ocr_server_url=unlimited_ocr_server_url,
            unlimited_ocr_model=unlimited_ocr_model,
            unlimited_ocr_fallback=unlimited_ocr_fallback,
            unlimited_ocr_min_chars=unlimited_ocr_min_chars,
            unlimited_ocr_dpi=unlimited_ocr_dpi,
            unlimited_ocr_timeout=unlimited_ocr_timeout,
        )
        if converted_dir.resolve() != job_dir:
            raise PipelineError(
                f"Converter returned an unexpected output directory: {converted_dir}"
            )

        extraction_manifest = read_json(job_dir / "manifest.json")
        manifest["steps"]["extract"] = {
            "status": "completed",
            "backend_used": extraction_manifest.get("backend_used"),
            "page_count": extraction_manifest.get("page_count", 0),
            "non_empty_pages": extraction_manifest.get("non_empty_pages", 0),
            "usable_pages": extraction_manifest.get("usable_pages", 0),
            "chunk_count": extraction_manifest.get("chunk_count", 0),
            "requires_ocr": extraction_manifest.get("requires_ocr", False),
            "fallback": extraction_manifest.get("fallback", {}),
        }
        manifest["outputs"]["markdown"] = str(job_dir / "document.md")
        manifest["outputs"]["extraction_manifest"] = str(job_dir / "manifest.json")

        qa_report = generate_qa_report(job_dir=job_dir)
        if run_visual_qa:
            try:
                visual_report = generate_visual_qa(
                    pdf_path=pdf_path,
                    job_dir=job_dir,
                    sample_limit=visual_sample_limit,
                    scale=visual_scale,
                )
            except Exception as visual_exc:
                manifest["steps"]["visual_qa"] = {
                    "status": "failed",
                    "error": f"{type(visual_exc).__name__}: {visual_exc}",
                }
                raise
            manifest["steps"]["visual_qa"] = {
                "status": "completed",
                "visual_status": visual_report["status"],
                "selected_pages": visual_report["selected_pages"],
                "flagged_pages": visual_report["flagged_pages"],
                "flag_counts": visual_report["flag_counts"],
            }
            manifest["outputs"]["visual_qa_json"] = str(job_dir / "visual_qa.json")
            manifest["outputs"]["visual_qa_contact_sheet"] = str(
                job_dir / visual_report["outputs"]["contact_sheet"]
            )
            qa_report = generate_qa_report(job_dir=job_dir)
        manifest["steps"]["qa"] = {
            "status": "completed",
            "qa_status": qa_report["status"],
            "status_reasons": qa_report["status_reasons"],
            "low_quality_pages": qa_report["pages"]["low_quality"],
            "reading_order_review_pages": qa_report["pages"]["reading_order_review"],
        }
        manifest["outputs"]["qa_report_markdown"] = str(job_dir / "qa_report.md")
        manifest["outputs"]["qa_report_json"] = str(job_dir / "qa_report.json")

        notes = [str(item) for item in extraction_manifest.get("notes", []) if item]
        if extraction_manifest.get("requires_ocr"):
            manifest["warnings"].append("Extraction backend reports that OCR is still required.")
        manifest["warnings"].extend(notes)
        if qa_report["status"] != "passed":
            reasons = ", ".join(qa_report["status_reasons"]) or "manual review required"
            manifest["warnings"].append(f"QA status {qa_report['status']}: {reasons}")
        if (
            extraction_manifest.get("requires_ocr")
            or not extraction_manifest.get("usable_pages", 0)
        ) and not allow_empty:
            detail = f" Details: {'; '.join(notes)}" if notes else ""
            raise PipelineError(
                "No usable page text was extracted. Install/select an OCR-capable backend or use "
                f"--allow-empty for diagnostics only.{detail}"
            )

        if stage_is_enabled(stop_after, "corpus"):
            corpus_dir = build_corpus(
                input_dir=job_dir,
                output_root=job_dir / "corpus",
                domain=domain,
                language=language,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            corpus_card = read_json(corpus_dir / "corpus_card.json")
            manifest["steps"]["corpus"] = {
                "status": "completed",
                "page_count": corpus_card.get("page_count", 0),
                "chunk_count": corpus_card.get("chunk_count", 0),
            }
            manifest["outputs"]["corpus"] = str(corpus_dir)

        if stage_is_enabled(stop_after, "clean"):
            clean_dir = clean_corpus(
                input_root=job_dir / "corpus",
                output_root=job_dir / "corpus_clean",
                domain=domain,
                language=language,
                chunk_size=clean_chunk_size,
                overlap=clean_overlap,
            )
            clean_card = read_json(clean_dir / "corpus_card.json")
            manifest["steps"]["clean"] = {
                "status": "completed",
                "page_count": clean_card.get("page_count", 0),
                "chunk_count": clean_card.get("chunk_count", 0),
            }
            manifest["outputs"]["clean_corpus"] = str(clean_dir)

        manifest["status"] = "completed_with_warnings" if manifest["warnings"] else "completed"
        manifest["completed_at"] = utc_now()
        write_json(manifest_path, manifest)
        return job_dir
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["completed_at"] = utc_now()
        manifest["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        write_json(manifest_path, manifest)
        raise


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", help="Source PDF file.")
    parser.add_argument("--output-root", default="output", help="Parent directory for stable per-PDF outputs.")
    parser.add_argument(
        "--backend",
        choices=("auto", "pypdf", "pymupdf4llm", "docling", "unlimited-ocr", "marker"),
        default="auto",
    )
    parser.add_argument("--page-range", default="", help="Physical PDF pages, for example 1-5.")
    parser.add_argument("--language", default="und", help="Corpus language tag, for example zh or en.")
    parser.add_argument("--domain", default="general_pdf", help="Corpus domain tag.")
    parser.add_argument("--chunk-size", type=int, default=1600)
    parser.add_argument("--overlap", type=int, default=200)
    parser.add_argument("--clean-chunk-size", type=int, default=1400)
    parser.add_argument("--clean-overlap", type=int, default=180)
    parser.add_argument("--runner-python", default="", help="Python executable for an external Docling environment.")
    parser.add_argument("--marker-command", default="marker_single")
    parser.add_argument("--force-ocr", action="store_true")
    parser.add_argument(
        "--unlimited-ocr-server-url",
        default="",
        help="OpenAI-compatible Unlimited-OCR server base URL.",
    )
    parser.add_argument("--unlimited-ocr-model", default=DEFAULT_UNLIMITED_OCR_MODEL)
    parser.add_argument(
        "--unlimited-ocr-fallback",
        action="store_true",
        help="Retry unusable or low-text pages and keep only better Unlimited-OCR text.",
    )
    parser.add_argument("--unlimited-ocr-min-chars", type=int, default=80)
    parser.add_argument("--unlimited-ocr-dpi", type=int, default=300)
    parser.add_argument("--unlimited-ocr-timeout", type=int, default=1200)
    parser.add_argument(
        "--stop-after",
        choices=("extract", "corpus", "clean"),
        default="clean",
        help="Last pipeline stage to run; default runs the complete pipeline.",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Keep diagnostic outputs even when no usable page text was extracted.",
    )
    parser.add_argument(
        "--visual-qa",
        action="store_true",
        help="Render representative pages and add visual layout checks to the QA report.",
    )
    parser.add_argument("--visual-sample-limit", type=int, default=12)
    parser.add_argument("--visual-scale", type=float, default=1.4)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite only files and directories managed by this pipeline.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        job_dir = run_pipeline(
            pdf_path=Path(args.pdf),
            output_root=Path(args.output_root),
            backend=args.backend,
            page_range=parse_page_range_arg(args.page_range),
            language=args.language,
            domain=args.domain,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            clean_chunk_size=args.clean_chunk_size,
            clean_overlap=args.clean_overlap,
            runner_python=args.runner_python or None,
            marker_command=args.marker_command,
            force_ocr=args.force_ocr,
            unlimited_ocr_server_url=args.unlimited_ocr_server_url,
            unlimited_ocr_model=args.unlimited_ocr_model,
            unlimited_ocr_fallback=args.unlimited_ocr_fallback,
            unlimited_ocr_min_chars=args.unlimited_ocr_min_chars,
            unlimited_ocr_dpi=args.unlimited_ocr_dpi,
            unlimited_ocr_timeout=args.unlimited_ocr_timeout,
            stop_after=args.stop_after,
            allow_empty=args.allow_empty,
            run_visual_qa=args.visual_qa,
            visual_sample_limit=args.visual_sample_limit,
            visual_scale=args.visual_scale,
            force=args.force,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    pipeline_manifest = read_json(job_dir / "pipeline_manifest.json")
    print(f"Pipeline status: {pipeline_manifest['status']}")
    print(f"Output: {job_dir}")
    print(f"Markdown: {job_dir / 'document.md'}")
    print(f"QA report: {job_dir / 'qa_report.md'}")
    if "visual_qa_contact_sheet" in pipeline_manifest["outputs"]:
        print(f"Visual QA: {pipeline_manifest['outputs']['visual_qa_contact_sheet']}")
    if "clean_corpus" in pipeline_manifest["outputs"]:
        print(f"Clean corpus: {pipeline_manifest['outputs']['clean_corpus']}")
    for warning in pipeline_manifest.get("warnings", []):
        print(f"warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
