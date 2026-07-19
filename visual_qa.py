#!/usr/bin/env python
"""Render representative PDF pages and generate deterministic visual QA metrics."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


VISUAL_QA_VERSION = 1


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_render_dependencies():
    try:
        import pypdfium2 as pdfium
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError(
            "Visual QA requires pypdfium2 and Pillow. Install requirements.txt first."
        ) from exc
    return pdfium, Image, ImageDraw


def unique_valid_pages(values: list[int], page_count: int) -> list[int]:
    result: list[int] = []
    seen: set[int] = set()
    for value in values:
        if 1 <= value <= page_count and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def source_page_span(manifest: dict[str, Any], page_count: int) -> tuple[int, int]:
    runtime_options = manifest.get("runtime_options", {})
    raw_range = runtime_options.get("page_range", []) if isinstance(runtime_options, dict) else []
    if isinstance(raw_range, list) and len(raw_range) == 2:
        try:
            start, end = int(raw_range[0]), int(raw_range[1])
            if 1 <= start <= end <= page_count:
                return start, end
        except (TypeError, ValueError):
            pass
    return 1, page_count


def select_visual_pages(
    *,
    qa_report: dict[str, Any],
    extraction_manifest: dict[str, Any],
    page_count: int,
    sample_limit: int,
    explicit_pages: list[int] | None = None,
) -> list[int]:
    if sample_limit <= 0:
        raise ValueError("sample_limit must be positive")
    if explicit_pages:
        selected = unique_valid_pages(explicit_pages, page_count)
        if not selected:
            raise ValueError("No requested visual QA page falls within the PDF page range")
        return selected[:sample_limit]

    start, end = source_page_span(extraction_manifest, page_count)
    middle = start + (end - start) // 2
    representative = [start, middle, end]
    pages = qa_report.get("pages", {})
    issue_pages: list[int] = []
    for key in (
        "low_quality_pages",
        "reading_order_review_pages",
        "empty_pages",
        "missing_page_records",
    ):
        for value in pages.get(key, []):
            try:
                issue_pages.append(int(value))
            except (TypeError, ValueError):
                continue

    selected = unique_valid_pages(representative + issue_pages, page_count)
    return selected[:sample_limit]


def histogram_metrics(gray_image: Any) -> tuple[float, float, float, float]:
    histogram = gray_image.histogram()
    total = max(1, sum(histogram))
    ink_ratio = sum(histogram[:245]) / total
    dark_ratio = sum(histogram[:80]) / total
    mean = sum(value * count for value, count in enumerate(histogram)) / total
    variance = sum(((value - mean) ** 2) * count for value, count in enumerate(histogram)) / total
    return ink_ratio, dark_ratio, mean, variance**0.5


def crop_ink_ratio(gray_image: Any, box: tuple[int, int, int, int]) -> float:
    crop = gray_image.crop(box)
    histogram = crop.histogram()
    total = max(1, sum(histogram))
    return sum(histogram[:245]) / total


def vertical_projection(gray_image: Any) -> list[float]:
    resampling = getattr(getattr(type(gray_image), "Resampling", None), "BILINEAR", 2)
    target_width = 180
    target_height = max(60, min(260, round(gray_image.height * target_width / gray_image.width)))
    small = gray_image.resize((target_width, target_height), resampling)
    pixels = small.load()
    return [
        sum(1 for y in range(target_height) if pixels[x, y] < 235) / target_height
        for x in range(target_width)
    ]


def analyze_rendered_page(image: Any) -> dict[str, Any]:
    gray = image.convert("L")
    width, height = gray.size
    ink_ratio, dark_ratio, mean, contrast = histogram_metrics(gray)
    border = max(2, round(min(width, height) * 0.015))
    border_ratios = [
        crop_ink_ratio(gray, (0, 0, width, border)),
        crop_ink_ratio(gray, (0, height - border, width, height)),
        crop_ink_ratio(gray, (0, 0, border, height)),
        crop_ink_ratio(gray, (width - border, 0, width, height)),
    ]
    border_ink_ratio = sum(border_ratios) / len(border_ratios)

    projection = vertical_projection(gray)
    left_ink = sum(projection[20:75]) / 55
    gutter_ink = sum(projection[82:98]) / 16
    right_ink = sum(projection[105:160]) / 55
    multi_column_review = (
        left_ink > 0.015
        and right_ink > 0.015
        and gutter_ink < min(left_ink, right_ink) * 0.35
    )

    flags: list[str] = []
    if ink_ratio < 0.003:
        flags.append("visually_blank")
    if 0.003 <= ink_ratio and contrast < 18:
        flags.append("low_contrast_scan")
    if ink_ratio > 0.55:
        flags.append("dense_or_dark_scan")
    if ink_ratio > 0.01 and border_ink_ratio > 0.08:
        flags.append("content_near_border")
    if multi_column_review:
        flags.append("multi_column_review")

    return {
        "width": width,
        "height": height,
        "ink_ratio": round(ink_ratio, 6),
        "dark_ratio": round(dark_ratio, 6),
        "mean_brightness": round(mean, 3),
        "contrast": round(contrast, 3),
        "border_ink_ratio": round(border_ink_ratio, 6),
        "left_ink_ratio": round(left_ink, 6),
        "gutter_ink_ratio": round(gutter_ink, 6),
        "right_ink_ratio": round(right_ink, 6),
        "flags": flags,
    }


def render_page(pdf: Any, page_number: int, scale: float) -> Any:
    page = pdf[page_number - 1]
    bitmap = None
    try:
        bitmap = page.render(scale=scale)
        image = bitmap.to_pil().convert("RGB").copy()
    finally:
        if bitmap is not None and hasattr(bitmap, "close"):
            bitmap.close()
        if hasattr(page, "close"):
            page.close()
    return image


def make_contact_sheet(
    *,
    page_results: list[dict[str, Any]],
    job_dir: Path,
    output_path: Path,
    Image: Any,
    ImageDraw: Any,
) -> None:
    columns = choose_contact_sheet_columns(len(page_results))
    cell_width = 380
    cell_height = 520
    label_height = 52
    rows = max(1, (len(page_results) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    resampling = getattr(getattr(Image, "Resampling", None), "LANCZOS", 1)

    for index, result in enumerate(page_results):
        row, column = divmod(index, columns)
        origin_x = column * cell_width
        origin_y = row * cell_height
        image_path = job_dir / result["image_path"]
        with Image.open(image_path) as source:
            thumbnail = source.convert("RGB")
            thumbnail.thumbnail((cell_width - 24, cell_height - label_height - 20), resampling)
        image_x = origin_x + (cell_width - thumbnail.width) // 2
        image_y = origin_y + label_height
        sheet.paste(thumbnail, (image_x, image_y))
        thumbnail.close()
        flags = ", ".join(result["flags"]) or "no visual flags"
        draw.text((origin_x + 10, origin_y + 8), f"Page {result['page']}", fill="black")
        draw.text((origin_x + 10, origin_y + 26), flags[:54], fill="#9b1c1c" if result["flags"] else "#166534")
        draw.rectangle(
            (origin_x, origin_y, origin_x + cell_width - 1, origin_y + cell_height - 1),
            outline="#cbd5e1",
            width=1,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="PNG", optimize=True)


def choose_contact_sheet_columns(page_count: int) -> int:
    """Keep small contact sheets compact while capping wider sheets at three columns."""
    if page_count <= 1:
        return 1
    if page_count == 4:
        return 2
    return min(3, page_count)


def parse_page_list(value: str) -> list[int]:
    if not value.strip():
        return []
    pages: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start <= 0 or end < start:
                raise ValueError("Page ranges must be positive and increasing")
            pages.extend(range(start, end + 1))
        else:
            page = int(item)
            if page <= 0:
                raise ValueError("Page numbers must be positive")
            pages.append(page)
    return pages


def generate_visual_qa(
    *,
    pdf_path: Path,
    job_dir: Path,
    sample_limit: int = 12,
    scale: float = 1.4,
    explicit_pages: list[int] | None = None,
) -> dict[str, Any]:
    if scale <= 0:
        raise ValueError("scale must be positive")
    pdf_path = pdf_path.resolve()
    job_dir = job_dir.resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    qa_path = job_dir / "qa_report.json"
    manifest_path = job_dir / "manifest.json"
    if not qa_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Visual QA requires qa_report.json and manifest.json at {job_dir}"
        )

    pdfium, Image, ImageDraw = load_render_dependencies()
    qa = read_json(qa_path)
    manifest = read_json(manifest_path)
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        page_count = len(pdf)
        selected_pages = select_visual_pages(
            qa_report=qa,
            extraction_manifest=manifest,
            page_count=page_count,
            sample_limit=sample_limit,
            explicit_pages=explicit_pages,
        )
        assets_dir = job_dir / "qa_assets"
        pages_dir = assets_dir / "pages"
        if pages_dir.is_dir():
            shutil.rmtree(pages_dir)
        pages_dir.mkdir(parents=True, exist_ok=True)

        page_results: list[dict[str, Any]] = []
        for page_number in selected_pages:
            image = render_page(pdf, page_number, scale)
            image_path = pages_dir / f"page_{page_number:04d}.png"
            image.save(image_path, format="PNG", optimize=True)
            metrics = analyze_rendered_page(image)
            image.close()
            page_results.append(
                {
                    "page": page_number,
                    "image_path": image_path.relative_to(job_dir).as_posix(),
                    **metrics,
                }
            )

        contact_sheet = assets_dir / "contact_sheet.png"
        make_contact_sheet(
            page_results=page_results,
            job_dir=job_dir,
            output_path=contact_sheet,
            Image=Image,
            ImageDraw=ImageDraw,
        )
    finally:
        if hasattr(pdf, "close"):
            pdf.close()

    flagged_pages = [row["page"] for row in page_results if row["flags"]]
    flag_counts = Counter(flag for row in page_results for flag in row["flags"])
    report: dict[str, Any] = {
        "visual_qa_version": VISUAL_QA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "warning" if flagged_pages else "passed",
        "source_file": pdf_path.name,
        "source_path": str(pdf_path),
        "pdf_page_count": page_count,
        "sample_limit": sample_limit,
        "render_scale": scale,
        "selected_pages": selected_pages,
        "flagged_pages": flagged_pages,
        "flag_counts": dict(sorted(flag_counts.items())),
        "page_results": page_results,
        "outputs": {
            "contact_sheet": contact_sheet.relative_to(job_dir).as_posix(),
            "pages_directory": pages_dir.relative_to(job_dir).as_posix(),
        },
    }
    write_json(job_dir / "visual_qa.json", report)
    return report


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", help="Source PDF.")
    parser.add_argument("job_dir", help="Converted bundle containing qa_report.json.")
    parser.add_argument("--sample-limit", type=int, default=12)
    parser.add_argument("--scale", type=float, default=1.4)
    parser.add_argument("--pages", default="", help="Optional pages such as 1,5,10-12.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        report = generate_visual_qa(
            pdf_path=Path(args.pdf),
            job_dir=Path(args.job_dir),
            sample_limit=args.sample_limit,
            scale=args.scale,
            explicit_pages=parse_page_list(args.pages),
        )
    except (FileNotFoundError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Visual QA status: {report['status']}")
    print(f"Selected pages: {report['selected_pages']}")
    print(f"Contact sheet: {Path(args.job_dir).resolve() / report['outputs']['contact_sheet']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
