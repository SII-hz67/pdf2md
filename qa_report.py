#!/usr/bin/env python
"""Generate page-level and asset-level QA reports for a converted PDF bundle."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pdf_to_agent import is_usable_text


QA_VERSION = 1


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected a JSON object at {path}:{line_number}")
        rows.append(row)
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def compact_page_numbers(page_numbers: list[int]) -> str:
    values = sorted(set(page_numbers))
    if not values:
        return "none"
    ranges: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


def page_number(row: dict[str, Any], fallback: int) -> int:
    value = row.get("page", row.get("physical_page", fallback))
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def assess_page(row: dict[str, Any], fallback_page: int) -> dict[str, Any]:
    number = page_number(row, fallback_page)
    text = str(row.get("text", ""))
    compact = "".join(char for char in text if not char.isspace())
    flags: list[str] = []

    if not compact:
        flags.append("empty_page")
    else:
        if len(compact) < 80:
            flags.append("low_text")
        if not is_usable_text(text):
            flags.append("unusable_text_layer")

        control_count = sum(
            1 for char in compact if unicodedata.category(char).startswith("C")
        )
        if control_count / len(compact) > 0.02:
            flags.append("control_characters")
        if "\ufffd" in compact:
            flags.append("replacement_characters")

        without_urls = re.sub(r"(?:https?://|www\.)\S+", "", compact, flags=re.IGNORECASE)
        if re.search(r"(?:https?://|www\.)", compact, flags=re.IGNORECASE) and sum(
            char.isalnum() for char in without_urls
        ) < 8:
            flags.append("url_watermark_only")

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) >= 8 and len(compact) >= 120:
            short_line_ratio = sum(len(line) <= 20 for line in lines) / len(lines)
            if short_line_ratio >= 0.7:
                flags.append("reading_order_review")

    return {
        "page": number,
        "char_count": len(text.strip()),
        "compact_char_count": len(compact),
        "usable": is_usable_text(text),
        "flags": flags,
    }


def expected_page_numbers(manifest: dict[str, Any], analyzed_pages: list[int]) -> list[int]:
    runtime_options = manifest.get("runtime_options", {})
    raw_range = runtime_options.get("page_range", []) if isinstance(runtime_options, dict) else []
    if isinstance(raw_range, list) and len(raw_range) == 2:
        try:
            start, end = int(raw_range[0]), int(raw_range[1])
            if start > 0 and end >= start:
                return list(range(start, end + 1))
        except (TypeError, ValueError):
            pass

    try:
        total = int(manifest.get("page_count", 0))
    except (TypeError, ValueError):
        total = 0
    if total > 0 and all(1 <= page <= total for page in analyzed_pages):
        return list(range(1, total + 1))
    return sorted(set(analyzed_pages))


def analyze_pages(
    pages: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    assessments = [assess_page(row, index) for index, row in enumerate(pages, start=1)]
    numbers = [row["page"] for row in assessments]
    expected = expected_page_numbers(manifest, numbers)
    missing_records = sorted(set(expected) - set(numbers))
    duplicates = sorted(number for number, count in Counter(numbers).items() if count > 1)
    sequence_issue = numbers != sorted(numbers) or bool(duplicates)

    empty_pages = [row["page"] for row in assessments if "empty_page" in row["flags"]]
    low_quality_flags = {
        "empty_page",
        "low_text",
        "unusable_text_layer",
        "control_characters",
        "replacement_characters",
        "url_watermark_only",
    }
    low_quality_pages = [
        row["page"] for row in assessments if low_quality_flags.intersection(row["flags"])
    ]
    reading_order_pages = [
        row["page"] for row in assessments if "reading_order_review" in row["flags"]
    ]

    return {
        "expected_total": len(expected) if expected else len(assessments),
        "analyzed_rows": len(assessments),
        "non_empty": sum("empty_page" not in row["flags"] for row in assessments),
        "usable": sum(bool(row["usable"]) for row in assessments),
        "empty": len(empty_pages),
        "low_quality": len(set(low_quality_pages)),
        "reading_order_review": len(set(reading_order_pages)),
        "missing_page_records": missing_records,
        "duplicate_page_records": duplicates,
        "sequence_issue": sequence_issue,
        "empty_pages": sorted(set(empty_pages)),
        "low_quality_pages": sorted(set(low_quality_pages)),
        "reading_order_review_pages": sorted(set(reading_order_pages)),
        "issues": [row for row in assessments if row["flags"]],
    }


def resolve_metadata_path(job_dir: Path, value: Path | None, filename: str) -> Path | None:
    if value is not None:
        candidate = value.resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"Metadata file not found: {candidate}")
        return candidate
    candidate = job_dir / filename
    return candidate if candidate.is_file() else None


def asset_exists(asset_path: Any, metadata_path: Path | None, job_dir: Path) -> bool:
    if not asset_path or metadata_path is None:
        return False
    candidate = Path(str(asset_path))
    if candidate.is_absolute():
        return candidate.is_file()
    return (metadata_path.parent / candidate).is_file() or (job_dir / candidate).is_file()


def analyze_assets(
    *,
    job_dir: Path,
    figures_path: Path | None,
    equations_path: Path | None,
    layout_blocks_path: Path | None,
) -> dict[str, Any]:
    figures = read_jsonl(figures_path) if figures_path else []
    equations = read_jsonl(equations_path) if equations_path else []
    layout_blocks = read_jsonl(layout_blocks_path) if layout_blocks_path else []

    figure_asset_rows = [row for row in figures if row.get("asset_path")]
    figure_assets_existing = sum(
        asset_exists(row.get("asset_path"), figures_path, job_dir) for row in figure_asset_rows
    )
    equation_asset_rows = [row for row in equations if row.get("asset_path")]
    equation_assets_existing = sum(
        asset_exists(row.get("asset_path"), equations_path, job_dir) for row in equation_asset_rows
    )
    block_counts = Counter(str(row.get("block_type", "unknown")) for row in layout_blocks)
    table_blocks = [row for row in layout_blocks if row.get("block_type") == "table"]
    table_asset_rows = [row for row in table_blocks if row.get("asset_path")]
    table_assets_existing = sum(
        asset_exists(row.get("asset_path"), layout_blocks_path, job_dir)
        for row in table_asset_rows
    )

    return {
        "figures": {
            "metadata_present": figures_path is not None,
            "metadata_file": str(figures_path) if figures_path else "",
            "metadata_rows": len(figures),
            "asset_references": len(figure_asset_rows),
            "assets_existing": figure_assets_existing,
            "assets_missing": len(figure_asset_rows) - figure_assets_existing,
            "unmatched_or_missing_asset": len(figures) - figure_assets_existing,
        },
        "equations": {
            "metadata_present": equations_path is not None,
            "metadata_file": str(equations_path) if equations_path else "",
            "metadata_rows": len(equations),
            "asset_references": len(equation_asset_rows),
            "assets_existing": equation_assets_existing,
            "assets_missing": len(equation_asset_rows) - equation_assets_existing,
            "unmatched_or_missing_asset": len(equations) - equation_assets_existing,
            "with_latex": sum(bool(row.get("latex")) for row in equations),
            "review_required": sum(
                bool(row.get("latex")) and row.get("latex_review_required") is True
                for row in equations
            ),
            "reviewed": sum(
                bool(row.get("latex")) and row.get("latex_review_required") is False
                for row in equations
            ),
        },
        "layout": {
            "metadata_present": layout_blocks_path is not None,
            "metadata_file": str(layout_blocks_path) if layout_blocks_path else "",
            "block_count": len(layout_blocks),
            "block_counts": dict(sorted(block_counts.items())),
            "table_blocks": len(table_blocks),
            "table_asset_references": len(table_asset_rows),
            "table_assets_existing": table_assets_existing,
            "table_assets_missing": len(table_blocks) - table_assets_existing,
        },
    }


def analyze_visual_qa(job_dir: Path) -> dict[str, Any]:
    visual_path = job_dir / "visual_qa.json"
    if not visual_path.is_file():
        return {
            "metadata_present": False,
            "metadata_file": "",
            "status": "not_run",
            "selected_pages": [],
            "flagged_pages": [],
            "flag_counts": {},
            "contact_sheet": "",
        }
    visual = read_json(visual_path)
    outputs = visual.get("outputs", {})
    return {
        "metadata_present": True,
        "metadata_file": str(visual_path),
        "status": str(visual.get("status", "unknown")),
        "selected_pages": list(visual.get("selected_pages", [])),
        "flagged_pages": list(visual.get("flagged_pages", [])),
        "flag_counts": dict(visual.get("flag_counts", {})),
        "contact_sheet": str(outputs.get("contact_sheet", "")) if isinstance(outputs, dict) else "",
    }


def build_recommendations(
    *,
    manifest: dict[str, Any],
    page_summary: dict[str, Any],
    assets: dict[str, Any],
    visual: dict[str, Any],
) -> list[str]:
    recommendations: list[str] = []
    if manifest.get("requires_ocr") or page_summary["usable"] == 0:
        recommendations.append("Run an OCR-capable backend such as Docling or Marker before using the corpus.")
    if page_summary["missing_page_records"]:
        recommendations.append("Review pages missing from pages.jsonl; the backend did not preserve page-level coverage.")
    if page_summary["empty"]:
        recommendations.append("Review explicit empty pages and decide whether they are blank scans or OCR failures.")
    if page_summary["low_quality"]:
        recommendations.append("Review low-quality pages against the source PDF before indexing or training.")
    if page_summary["reading_order_review"] or page_summary["sequence_issue"]:
        recommendations.append("Inspect flagged pages for multi-column, fragmented, duplicate, or out-of-order text.")
    if (
        assets["figures"]["unmatched_or_missing_asset"]
        or assets["equations"]["unmatched_or_missing_asset"]
    ):
        recommendations.append("Regenerate or rebind missing figure/equation assets.")
    if assets["equations"]["review_required"]:
        recommendations.append("Review automatic formula OCR against the retained equation screenshots.")
    if assets["layout"]["table_blocks"] and not assets["layout"]["table_assets_existing"]:
        recommendations.append("Review table linearization; no verified table asset is available.")
    if not any(
        assets[name]["metadata_present"] for name in ("figures", "equations", "layout")
    ):
        recommendations.append("Run the layout-aware asset pipeline when figure, formula, or table QA is required.")
    if not visual["metadata_present"]:
        recommendations.append("Run visual QA to inspect representative rendered pages and layout risk signals.")
    elif visual["flagged_pages"]:
        recommendations.append("Inspect the visual QA contact sheet and flagged page PNGs against the source PDF.")
    return recommendations


def determine_status(
    manifest: dict[str, Any],
    pages: dict[str, Any],
    assets: dict[str, Any],
    visual: dict[str, Any],
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if manifest.get("requires_ocr"):
        reasons.append("extraction_requires_ocr")
    if pages["usable"] == 0:
        reasons.append("no_usable_pages")
    if reasons:
        return "failed", reasons

    warning_checks = {
        "missing_page_records": bool(pages["missing_page_records"]),
        "duplicate_or_out_of_order_pages": pages["sequence_issue"],
        "empty_pages": pages["empty"] > 0,
        "low_quality_pages": pages["low_quality"] > 0,
        "reading_order_review": pages["reading_order_review"] > 0,
        "unmatched_or_missing_figure_assets": assets["figures"]["unmatched_or_missing_asset"] > 0,
        "unmatched_or_missing_equation_assets": assets["equations"]["unmatched_or_missing_asset"] > 0,
        "formula_review_required": assets["equations"]["review_required"] > 0,
        "missing_table_assets": assets["layout"]["table_assets_missing"] > 0,
        "visual_qa_flags": bool(visual["flagged_pages"]),
    }
    reasons.extend(name for name, active in warning_checks.items() if active)
    return ("warning", reasons) if reasons else ("passed", [])


def render_markdown(report: dict[str, Any]) -> str:
    pages = report["pages"]
    assets = report["assets"]
    visual = report["visual"]
    contact_sheet = visual["contact_sheet"]
    contact_link = f"[{contact_sheet}]({contact_sheet})" if contact_sheet else "not generated"
    lines = [
        f"# {report['source_file']} QA Report",
        "",
        f"**Status:** `{report['status']}`",
        "",
        "## Document Overview",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Backend requested | {report['backend_requested']} |",
        f"| Backend used | {report['backend_used']} |",
        f"| Requires OCR | {str(report['requires_ocr']).lower()} |",
        f"| Expected pages | {pages['expected_total']} |",
        f"| Page rows analyzed | {pages['analyzed_rows']} |",
        f"| Non-empty pages | {pages['non_empty']} |",
        f"| Usable pages | {pages['usable']} |",
        f"| Empty pages | {pages['empty']} |",
        f"| Low-quality pages | {pages['low_quality']} |",
        f"| Reading-order review pages | {pages['reading_order_review']} |",
        "",
        "## Page Coverage and Issues",
        "",
        f"- Missing page records: {compact_page_numbers(pages['missing_page_records'])}",
        f"- Duplicate page records: {compact_page_numbers(pages['duplicate_page_records'])}",
        f"- Empty pages: {compact_page_numbers(pages['empty_pages'])}",
        f"- Low-quality pages: {compact_page_numbers(pages['low_quality_pages'])}",
        f"- Reading-order review: {compact_page_numbers(pages['reading_order_review_pages'])}",
        "",
    ]
    if pages["issues"]:
        lines.extend(["| Page | Characters | Flags |", "| ---: | ---: | --- |"]) 
        for issue in pages["issues"][:100]:
            lines.append(
                f"| {issue['page']} | {issue['char_count']} | {', '.join(issue['flags'])} |"
            )
        if len(pages["issues"]) > 100:
            lines.append(f"| ... | ... | {len(pages['issues']) - 100} additional rows in qa_report.json |")
        lines.append("")
    else:
        lines.extend(["No page-level issues were detected by the current heuristics.", ""])

    lines.extend(
        [
            "## Layout Assets",
            "",
            "| Asset type | Metadata rows/blocks | Existing assets | Missing assets |",
            "| --- | ---: | ---: | ---: |",
            f"| Figures | {assets['figures']['metadata_rows']} | {assets['figures']['assets_existing']} | {assets['figures']['unmatched_or_missing_asset']} |",
            f"| Equations | {assets['equations']['metadata_rows']} | {assets['equations']['assets_existing']} | {assets['equations']['unmatched_or_missing_asset']} |",
            f"| Tables | {assets['layout']['table_blocks']} | {assets['layout']['table_assets_existing']} | {assets['layout']['table_assets_missing']} |",
            "",
            f"- Equations with LaTeX: {assets['equations']['with_latex']}",
            f"- Formula OCR review required: {assets['equations']['review_required']}",
            f"- Formula OCR reviewed: {assets['equations']['reviewed']}",
            f"- Layout block counts: `{json.dumps(assets['layout']['block_counts'], ensure_ascii=False)}`",
            "",
            "## Visual QA",
            "",
            f"- Status: `{visual['status']}`",
            f"- Selected pages: {compact_page_numbers([int(item) for item in visual['selected_pages']])}",
            f"- Flagged pages: {compact_page_numbers([int(item) for item in visual['flagged_pages']])}",
            f"- Flag counts: `{json.dumps(visual['flag_counts'], ensure_ascii=False)}`",
            f"- Contact sheet: {contact_link}",
            "",
            "## Recommendations",
            "",
        ]
    )
    recommendations = report["recommendations"]
    lines.extend(f"- {item}" for item in recommendations)
    if not recommendations:
        lines.append("- No blocking QA action was identified by the current checks.")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This report uses deterministic heuristics. Complex multi-column pages, cross-page figures, and table reading order still require visual review against the source PDF.",
            "",
        ]
    )
    return "\n".join(lines)


def generate_qa_report(
    *,
    job_dir: Path,
    output_md: Path | None = None,
    output_json: Path | None = None,
    figures_jsonl: Path | None = None,
    equations_jsonl: Path | None = None,
    layout_blocks_jsonl: Path | None = None,
) -> dict[str, Any]:
    job_dir = job_dir.resolve()
    manifest_path = job_dir / "manifest.json"
    pages_path = job_dir / "pages.jsonl"
    if not manifest_path.is_file() or not pages_path.is_file():
        raise FileNotFoundError(
            f"Converted bundle is incomplete at {job_dir}; manifest.json and pages.jsonl are required."
        )

    manifest = read_json(manifest_path)
    pages = read_jsonl(pages_path)
    page_summary = analyze_pages(pages, manifest)
    figures_path = resolve_metadata_path(job_dir, figures_jsonl, "figures.jsonl")
    equations_path = resolve_metadata_path(job_dir, equations_jsonl, "equations.jsonl")
    layout_path = resolve_metadata_path(job_dir, layout_blocks_jsonl, "layout_blocks.jsonl")
    assets = analyze_assets(
        job_dir=job_dir,
        figures_path=figures_path,
        equations_path=equations_path,
        layout_blocks_path=layout_path,
    )
    visual = analyze_visual_qa(job_dir)
    status, status_reasons = determine_status(manifest, page_summary, assets, visual)
    report: dict[str, Any] = {
        "qa_version": QA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "status_reasons": status_reasons,
        "source_file": str(manifest.get("source_file", job_dir.name)),
        "backend_requested": str(manifest.get("backend_requested", "unknown")),
        "backend_used": str(manifest.get("backend_used", "unknown")),
        "requires_ocr": bool(manifest.get("requires_ocr", False)),
        "pages": page_summary,
        "assets": assets,
        "visual": visual,
    }
    report["recommendations"] = build_recommendations(
        manifest=manifest,
        page_summary=page_summary,
        assets=assets,
        visual=visual,
    )

    output_md = (output_md or job_dir / "qa_report.md").resolve()
    output_json = (output_json or job_dir / "qa_report.json").resolve()
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown(report), encoding="utf-8")
    write_json(output_json, report)
    return report


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", help="Converted PDF output directory.")
    parser.add_argument("--output-md", default="")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--figures-jsonl", default="")
    parser.add_argument("--equations-jsonl", default="")
    parser.add_argument("--layout-blocks-jsonl", default="")
    return parser.parse_args(argv)


def optional_path(value: str) -> Path | None:
    return Path(value) if value else None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        report = generate_qa_report(
            job_dir=Path(args.job_dir),
            output_md=optional_path(args.output_md),
            output_json=optional_path(args.output_json),
            figures_jsonl=optional_path(args.figures_jsonl),
            equations_jsonl=optional_path(args.equations_jsonl),
            layout_blocks_jsonl=optional_path(args.layout_blocks_jsonl),
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"QA status: {report['status']}")
    print(f"Markdown: {Path(args.output_md).resolve() if args.output_md else Path(args.job_dir).resolve() / 'qa_report.md'}")
    print(f"JSON: {Path(args.output_json).resolve() if args.output_json else Path(args.job_dir).resolve() / 'qa_report.json'}")
    return 2 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
