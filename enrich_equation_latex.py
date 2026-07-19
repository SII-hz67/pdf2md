#!/usr/bin/env python
"""Attach automatic or manually corrected LaTeX to equation metadata.

The script supports a layered workflow:

1. recognize equation crop images with an optional OCR engine;
2. merge manual/external JSONL corrections last;
3. preserve the original equation metadata and source crops for review.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parent
Recognizer = Callable[[Path, dict[str, Any]], str]


def resolve_input_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_manual_latex(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        equation_id = str(row.get("equation_id", "")).strip()
        latex = normalize_latex(str(row.get("latex", "")))
        if equation_id and (latex or row.get("omit_from_output")):
            by_id[equation_id] = row
    return by_id


def normalize_latex(value: str) -> str:
    latex = value.strip()
    wrappers = (("$$", "$$"), ("\\[", "\\]"), ("$", "$"))
    for prefix, suffix in wrappers:
        if latex.startswith(prefix) and latex.endswith(suffix):
            latex = latex[len(prefix) : -len(suffix)].strip()
            break
    return latex


def parse_page_range(value: str) -> tuple[int, int] | None:
    if not value:
        return None
    match = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", value)
    if not match:
        raise argparse.ArgumentTypeError("page range must be N or N-M")
    start = int(match.group(1))
    end = int(match.group(2) or start)
    if end < start:
        raise argparse.ArgumentTypeError("page range end must be >= start")
    return start, end


def resolve_asset_path(row: dict[str, Any], metadata_path: Path, asset_root: Path | None) -> Path | None:
    value = str(row.get("asset_path", "")).strip()
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path if path.exists() else None
    candidates = []
    if asset_root is not None:
        candidates.append(asset_root / path)
    candidates.extend([metadata_path.parent / path, ROOT / path])
    return next((candidate for candidate in candidates if candidate.exists()), None)


def formula_core_box(row: dict[str, Any], image_size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    formula = row.get("formula_bbox")
    if not isinstance(formula, dict):
        return None
    try:
        formula_l = float(formula["l"])
        formula_t = float(formula["t"])
        formula_r = float(formula["r"])
        formula_b = float(formula["b"])
    except (KeyError, TypeError, ValueError):
        return None

    crop = row.get("crop_bbox")
    if isinstance(crop, dict):
        try:
            crop_l = float(crop["l"])
            crop_t = float(crop["t"])
            crop_r = float(crop["r"])
            crop_b = float(crop["b"])
        except (KeyError, TypeError, ValueError):
            return None
    else:
        # Backward compatibility with crops generated before crop_bbox was saved.
        crop_l = formula_l - 120.0
        crop_t = formula_t + 14.0
        crop_r = formula_r + 120.0
        crop_b = formula_b - 14.0

    crop_width = crop_r - crop_l
    crop_height = crop_t - crop_b
    if crop_width <= 0 or crop_height <= 0:
        return None
    image_width, image_height = image_size
    padding = 8
    x1 = round((formula_l - crop_l) / crop_width * image_width) - padding
    x2 = round((formula_r - crop_l) / crop_width * image_width) + padding
    y1 = round((crop_t - formula_t) / crop_height * image_height) - padding
    y2 = round((crop_t - formula_b) / crop_height * image_height) + padding
    return (
        max(0, x1),
        max(0, y1),
        min(image_width, x2),
        min(image_height, y2),
    )


def preprocess_formula_image(image: Any, row: dict[str, Any]) -> Any:
    import numpy as np
    from PIL import Image

    core_box = formula_core_box(row, image.size)
    if core_box is not None:
        image = image.crop(core_box)
    gray = np.asarray(image.convert("L")).copy()

    # Remove light scan bleed while retaining small subscripts and thin strokes.
    gray[gray > 205] = 255
    foreground = gray < 205
    if not foreground.any():
        return Image.fromarray(gray)

    ys, xs = np.where(foreground)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    occupied = foreground[y_min : y_max + 1].any(axis=0)

    # Printed equation numbers are usually isolated at the far right. Remove
    # them only when a large blank gap clearly separates them from the formula.
    gap_start: int | None = None
    gap_threshold = max(24, round((x_max - x_min + 1) * 0.15))
    index = x_min
    while index <= x_max:
        if occupied[index]:
            index += 1
            continue
        end = index
        while end <= x_max and not occupied[end]:
            end += 1
        if (
            end - index >= gap_threshold
            and index >= x_min + round((x_max - x_min + 1) * 0.25)
        ):
            gap_start = index
            break
        index = end
    if gap_start is not None:
        x_max = gap_start - 1

    padding = 8
    x1 = max(0, x_min - padding)
    y1 = max(0, y_min - padding)
    x2 = min(gray.shape[1], x_max + padding + 1)
    y2 = min(gray.shape[0], y_max + padding + 1)
    prepared = Image.fromarray(gray[y1:y2, x1:x2])
    if prepared.height < 160:
        prepared = prepared.resize(
            (prepared.width * 2, prepared.height * 2),
            Image.Resampling.LANCZOS,
        )
    return prepared


def build_pix2tex_recognizer(no_resize: bool, preprocess: bool) -> Recognizer:
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    try:
        from PIL import Image
        from pix2tex.cli import LatexOCR
    except ImportError as exc:
        raise SystemExit(
            "pix2tex is not installed. Run: python -m pip install -r requirements-formula.txt"
        ) from exc

    model = LatexOCR()

    def recognize(path: Path, row: dict[str, Any]) -> str:
        with Image.open(path) as image:
            prepared = image.convert("RGB")
            if preprocess:
                prepared = preprocess_formula_image(prepared, row)
            return normalize_latex(model(prepared, resize=not no_resize))

    return recognize


def select_for_ocr(
    row: dict[str, Any],
    equation_ids: set[str],
    page_range: tuple[int, int] | None,
    overwrite_latex: bool,
) -> bool:
    equation_id = str(row.get("equation_id", "")).strip()
    if equation_ids and equation_id not in equation_ids:
        return False
    if page_range is not None:
        try:
            page = int(row.get("physical_page", 0))
        except (TypeError, ValueError):
            return False
        if not page_range[0] <= page <= page_range[1]:
            return False
    return overwrite_latex or not normalize_latex(str(row.get("latex", "")))


def recognize_rows(
    equations: list[dict[str, Any]],
    metadata_path: Path,
    recognizer: Recognizer,
    engine_name: str,
    equation_ids: set[str],
    page_range: tuple[int, int] | None,
    overwrite_latex: bool,
    asset_root: Path | None,
    fail_fast: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    output: list[dict[str, Any]] = []
    stats = {"selected": 0, "recognized": 0, "missing_assets": 0, "errors": 0}
    for row in equations:
        new_row = dict(row)
        if not select_for_ocr(new_row, equation_ids, page_range, overwrite_latex):
            output.append(new_row)
            continue
        stats["selected"] += 1
        asset_path = resolve_asset_path(new_row, metadata_path, asset_root)
        if asset_path is None:
            new_row["latex_error"] = "equation asset not found"
            stats["missing_assets"] += 1
            output.append(new_row)
            continue
        try:
            latex = recognizer(asset_path, new_row)
            if latex:
                new_row["latex"] = latex
                new_row["latex_confidence"] = None
                new_row["latex_source"] = engine_name
                new_row["latex_review_required"] = True
                new_row.pop("latex_error", None)
                stats["recognized"] += 1
            else:
                new_row["latex_error"] = f"{engine_name} returned empty output"
                stats["errors"] += 1
        except Exception as exc:
            if fail_fast:
                raise
            new_row["latex_error"] = f"{type(exc).__name__}: {exc}"
            stats["errors"] += 1
        output.append(new_row)
    return output, stats


def apply_manual_rows(
    equations: list[dict[str, Any]],
    manual_rows: dict[str, dict[str, Any]],
    latex_source: str,
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in equations:
        new_row = dict(row)
        equation_id = str(new_row.get("equation_id", "")).strip()
        manual = manual_rows.get(equation_id)
        if manual:
            latex = normalize_latex(str(manual.get("latex", "")))
            new_row["latex"] = latex
            new_row["latex_confidence"] = manual.get("latex_confidence", 1.0) if latex else None
            new_row["latex_source"] = str(manual.get("latex_source", latex_source)) if latex else ""
            new_row["latex_review_required"] = False if latex else None
            for field in ("omit_from_output", "omit_reason"):
                if field in manual:
                    new_row[field] = manual[field]
            new_row.pop("latex_error", None)
        else:
            new_row.setdefault("latex", "")
            new_row.setdefault("latex_confidence", None)
            new_row.setdefault("latex_source", "")
        enriched.append(new_row)
    return enriched


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equations-jsonl", required=True, help="Equation metadata JSONL.")
    parser.add_argument("--manual-jsonl", default="", help="Optional corrections keyed by equation_id.")
    parser.add_argument("--output-jsonl", default="", help="Defaults to overwriting --equations-jsonl.")
    parser.add_argument("--latex-source", default="manual", help="Source label for manual corrections.")
    parser.add_argument("--engine", choices=("none", "pix2tex"), default="none")
    parser.add_argument("--equation-ids", default="", help="Comma-separated IDs; empty selects all.")
    parser.add_argument("--page-range", type=parse_page_range, default=None, help="N or N-M.")
    parser.add_argument("--asset-root", default="", help="Optional base directory for asset_path.")
    parser.add_argument("--overwrite-latex", action="store_true")
    parser.add_argument("--no-resize", action="store_true", help="Disable pix2tex adaptive resizing.")
    parser.add_argument("--no-preprocess", action="store_true", help="Send the original crop to pix2tex.")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    equations_path = resolve_input_path(args.equations_jsonl)
    output_path = resolve_input_path(args.output_jsonl) if args.output_jsonl else equations_path
    manual_rows = (
        load_manual_latex(resolve_input_path(args.manual_jsonl)) if args.manual_jsonl else {}
    )
    equations = read_jsonl(equations_path)
    if not equations:
        raise SystemExit(f"No equations found: {equations_path}")

    stats = {"selected": 0, "recognized": 0, "missing_assets": 0, "errors": 0}
    if args.engine == "pix2tex":
        recognizer = build_pix2tex_recognizer(args.no_resize, not args.no_preprocess)
        equation_ids = {item.strip() for item in args.equation_ids.split(",") if item.strip()}
        asset_root = resolve_input_path(args.asset_root) if args.asset_root else None
        equations, stats = recognize_rows(
            equations,
            equations_path,
            recognizer,
            args.engine,
            equation_ids,
            args.page_range,
            args.overwrite_latex,
            asset_root,
            args.fail_fast,
        )

    enriched = apply_manual_rows(equations, manual_rows, args.latex_source)
    write_jsonl(output_path, enriched)
    print(output_path)
    print(
        {
            "equations": len(enriched),
            "latex_filled": sum(1 for row in enriched if row.get("latex")),
            "manual_rows": len(manual_rows),
            **stats,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
