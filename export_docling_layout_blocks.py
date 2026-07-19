#!/usr/bin/env python
"""Export docling layout items as reading-order JSONL blocks.

The output is a stable intermediate layer for book/paper conversion:

- text blocks from docling text items;
- formula blocks from docling FormulaItem objects;
- picture blocks from docling PictureItem objects;
- table blocks when the docling version exposes them.

Optional figure/equation metadata can be joined into the blocks so Markdown
generation can reference cropped assets while preserving the original layout
order.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from docling.document_converter import DocumentConverter


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Box:
    page: int
    l: float
    t: float
    r: float
    b: float


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def prov_to_box(prov: Any) -> Box | None:
    if not prov:
        return None
    item = prov[0]
    bbox = item.bbox
    return Box(
        page=int(item.page_no),
        l=float(bbox.l),
        t=float(bbox.t),
        r=float(bbox.r),
        b=float(bbox.b),
    )


def row_box(row: dict[str, Any], key: str) -> Box | None:
    data = row.get(key)
    if not isinstance(data, dict):
        return None
    try:
        return Box(
            page=int(row["physical_page"]),
            l=float(data["l"]),
            t=float(data["t"]),
            r=float(data["r"]),
            b=float(data["b"]),
        )
    except Exception:
        return None


def box_area(box: Box) -> float:
    return max(0.0, box.r - box.l) * max(0.0, box.t - box.b)


def overlap_ratio(a: Box, b: Box) -> float:
    if a.page != b.page:
        return 0.0
    overlap_w = max(0.0, min(a.r, b.r) - max(a.l, b.l))
    overlap_h = max(0.0, min(a.t, b.t) - max(a.b, b.b))
    overlap = overlap_w * overlap_h
    return overlap / max(1.0, min(box_area(a), box_area(b)))


def box_distance(a: Box, b: Box) -> float:
    if a.page != b.page:
        return float("inf")
    return abs(a.l - b.l) + abs(a.t - b.t) + abs(a.r - b.r) + abs(a.b - b.b)


def match_equation(block_box: Box, equation_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates: list[tuple[float, dict[str, Any]]] = []
    for row in equation_rows:
        eq_box = row_box(row, "formula_bbox")
        if not eq_box or eq_box.page != block_box.page:
            continue
        distance = box_distance(block_box, eq_box)
        if distance <= 80:
            candidates.append((distance, row))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def match_figure(block_ref: str, block_box: Box, figure_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    by_ref = [
        row
        for row in figure_rows
        if block_ref and block_ref in [str(item) for item in row.get("picture_refs", [])]
    ]
    if by_ref:
        return by_ref[0]

    candidates: list[tuple[float, dict[str, Any]]] = []
    for row in figure_rows:
        crop_box = row_box(row, "crop_bbox")
        if not crop_box or crop_box.page != block_box.page:
            continue
        overlap = overlap_ratio(block_box, crop_box)
        if overlap > 0:
            candidates.append((-overlap, row))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def text_from_item(item: Any) -> str:
    text = getattr(item, "text", "") or ""
    return str(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def page_size(doc: Any, page_no: int) -> dict[str, float]:
    size = doc.pages[page_no].size
    return {"width": float(size.width), "height": float(size.height)}


def make_block(
    *,
    block_type: str,
    item: Any,
    box: Box,
    doc: Any,
    source_file: str,
) -> dict[str, Any]:
    self_ref = str(getattr(item, "self_ref", "") or "")
    block = {
        "source_file": source_file,
        "physical_page": box.page,
        "block_type": block_type,
        "docling_type": type(item).__name__,
        "self_ref": self_ref,
        "text": text_from_item(item),
        "bbox": asdict(box),
        "page_size": page_size(doc, box.page),
    }
    return block


def collect_blocks(
    doc: Any,
    source_file: str,
    figure_rows: list[dict[str, Any]],
    equation_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []

    # Docling's document tree is the authoritative reading order. Coordinate
    # sorting interleaves the left and right columns of academic papers.
    if hasattr(doc, "iterate_items"):
        ordered_items = [item for item, _level in doc.iterate_items(with_groups=False)]
    else:
        ordered_items = [
            *getattr(doc, "texts", []),
            *getattr(doc, "pictures", []),
            *getattr(doc, "tables", []),
        ]

    seen_refs: set[str] = set()
    for item in ordered_items:
        box = prov_to_box(getattr(item, "prov", None))
        if not box:
            continue
        item_type = type(item).__name__
        self_ref = str(getattr(item, "self_ref", "") or "")
        if self_ref and self_ref in seen_refs:
            continue
        if self_ref:
            seen_refs.add(self_ref)

        if item_type == "FormulaItem":
            block_type = "formula"
        elif item_type == "PictureItem":
            block_type = "picture"
        elif item_type == "TableItem":
            block_type = "table"
        elif item_type.endswith("TextItem") or item_type in {
            "SectionHeaderItem",
            "TitleItem",
            "ListItem",
            "CodeItem",
        }:
            block_type = "text"
        else:
            continue

        block = make_block(block_type=block_type, item=item, box=box, doc=doc, source_file=source_file)
        if block_type == "formula":
            match = match_equation(box, equation_rows)
            if match:
                block.update(
                    {
                        "equation_id": match.get("equation_id", ""),
                        "asset_path": match.get("asset_path", ""),
                        "context": match.get("context", ""),
                        "latex": match.get("latex", ""),
                        "latex_confidence": match.get("latex_confidence", None),
                        "latex_source": match.get("latex_source", ""),
                        "latex_review_required": match.get("latex_review_required", None),
                    }
                )
        elif block_type == "picture":
            match = match_figure(block["self_ref"], box, figure_rows)
            if match:
                block.update(
                    {
                        "label": match.get("label", ""),
                        "asset_path": match.get("asset_path", ""),
                        "figure_mode": match.get("mode", ""),
                    }
                )
        blocks.append(block)

    blocks = drop_composite_formula_blocks(blocks)
    for sequence_no, row in enumerate(blocks, start=1):
        row["sequence_no"] = sequence_no
        row["page_sequence_no"] = sum(
            1 for prev in blocks[:sequence_no] if prev["physical_page"] == row["physical_page"]
        )
    return blocks


def drop_composite_formula_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove parent formula detections that duplicate multiple child formulas."""

    formulas = [row for row in blocks if row.get("block_type") == "formula"]
    dropped_ids: set[int] = set()
    for candidate in formulas:
        box = candidate["bbox"]
        height = float(box["t"]) - float(box["b"])
        if height <= 0:
            continue
        children = 0
        for other in formulas:
            if other is candidate or other["physical_page"] != candidate["physical_page"]:
                continue
            other_box = other["bbox"]
            other_height = float(other_box["t"]) - float(other_box["b"])
            if other_height <= 0 or height < other_height * 1.5:
                continue
            vertical_overlap = max(
                0.0,
                min(float(box["t"]), float(other_box["t"]))
                - max(float(box["b"]), float(other_box["b"])),
            )
            horizontal_overlap = max(
                0.0,
                min(float(box["r"]), float(other_box["r"]))
                - max(float(box["l"]), float(other_box["l"])),
            )
            if vertical_overlap / other_height >= 0.45 and horizontal_overlap > 0:
                children += 1
        if children >= 2:
            dropped_ids.add(id(candidate))
    return [row for row in blocks if id(row) not in dropped_ids]


def resolve_pdf(root: Path, pdf_arg: str) -> Path:
    path = Path(pdf_arg)
    return path if path.is_absolute() else root / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, help="Input PDF path.")
    parser.add_argument("--page-range", default="", help="Physical PDF page range, e.g. 34-45.")
    parser.add_argument("--figures-jsonl", default="output/figures.jsonl")
    parser.add_argument("--equations-jsonl", default="output/equations.jsonl")
    parser.add_argument("--output-jsonl", default="output/layout_blocks.jsonl")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pdf_path = resolve_pdf(ROOT, args.pdf)
    output_jsonl = ROOT / args.output_jsonl
    figure_rows = read_jsonl(ROOT / args.figures_jsonl)
    equation_rows = read_jsonl(ROOT / args.equations_jsonl)

    page_range = None
    if args.page_range:
        start, end = [int(part) for part in args.page_range.split("-", 1)]
        page_range = (start, end)

    result = DocumentConverter().convert(str(pdf_path), page_range=page_range)
    blocks = collect_blocks(result.document, pdf_path.name, figure_rows, equation_rows)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for block in blocks:
            handle.write(json.dumps(block, ensure_ascii=False) + "\n")

    counts: dict[str, int] = {}
    for block in blocks:
        counts[block["block_type"]] = counts.get(block["block_type"], 0) + 1
    print(output_jsonl)
    print({"blocks": len(blocks), "counts": counts})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
