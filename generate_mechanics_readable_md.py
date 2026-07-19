#!/usr/bin/env python
"""Generate readable Markdown from Docling layout blocks or a clean corpus.

Preferred input is docling layout blocks exported by
`export_docling_layout_blocks.py`. If no layout block file is available, the
script falls back to the older clean-corpus text plus figure/equation metadata
path.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_RENDER_HEIGHT_PX = 2400

MATH_SYMBOL_RE = re.compile(
    r"(=|∑|Σ|±|×|→|≤|≥|α|β|γ|θ|λ|μ|φ|ω|sin|cos|tan|cot)",
    re.IGNORECASE,
)
MATH_NAME_RE = re.compile(r"\b(F|M|P|N|G|R|T|x|y|z|AB|AC|BC|OA|OB|OC)[A-Za-z0-9,_'′]*\b")
FIGURE_FILE_RE = re.compile(r"p(?P<page>\d+)_fig_(?P<chapter>\d+)_(?P<number>\d+)\.png$")

GREEK_LATEX = {
    "α": r"\alpha",
    "β": r"\beta",
    "θ": r"\theta",
    "μ": r"\mu",
}

# OCR text items that are real displayed formulas but were not emitted as
# Docling FormulaItem blocks. The key uses the physical page and Docling
# self_ref so repeated OCR strings such as ``∑F=0`` can retain the correct
# x/y/z subscript from the source page.
TEXT_DISPLAY_LATEX_BY_REF: dict[tuple[int, str], str] = {
    (37, "#/texts/149"): r"fh = 34.5\,\mathrm{mm}, \qquad he = 34.5\,\mathrm{mm}",
    (41, "#/texts/5"): r"F_{Rx} = F_{1x} + F_{2x} + F_{3x} + F_{4x}",
    (41, "#/texts/6"): r"= F_1 \cos \alpha_1 + F_2 \cos \alpha_2 + F_3 \cos \alpha_3 + F_4 \cos \alpha_4",
    (41, "#/texts/7"): r"= F_1 \cos 60^\circ + F_2 \cos 0^\circ + F_3 \cos 30^\circ + F_4 \cos 70^\circ",
    (41, "#/texts/8"): r"= 360\,\mathrm{N} \times 0.5 + 550\,\mathrm{N} \times 1 + 380\,\mathrm{N} \times 0.866 + 300\,\mathrm{N} \times 0.342",
    (41, "#/texts/9"): r"= 1162\,\mathrm{N}",
    (46, "#/texts/138"): r"\mathrm{A}.\; F_R = F_4",
    (46, "#/texts/140"): r"\mathrm{B}.\; F_R = 2F_4",
    (46, "#/texts/139"): r"\mathrm{C}.\; F_R = -F_4",
    (46, "#/texts/141"): r"\mathrm{D}.\; F_R = -2F_4",
    (46, "#/texts/179"): r"\sum F_x = 0",
    (46, "#/texts/180"): r"\sum F_y = 0",
    (47, "#/texts/190"): r"\sum F_x = 0",
    (47, "#/texts/191"): r"\sum F_y = 0",
    (47, "#/texts/194"): r"\sum F_z = 0",
    (47, "#/texts/212"): r"F_B = \sqrt{2}\,F",
}

TEXT_CONTENT_OVERRIDES_BY_REF: dict[tuple[int, str], str] = {
    (36, "#/texts/128"): "例2-1 图2-5a中钢梁的重量G=6kN，θ=30°，试求平衡时钢丝绳的约束反力。",
    (41, "#/texts/2"): "例2-4 如图2-10所示，作用于吊环螺钉上的四个力F1、F2、F3和F4构成平面汇交力系。已知各力的大小和方向为F1=360N，α1=60°；F2=550N，α2=0°；F3=380N，α3=30°；F4=300N，α4=70°。试用解析法求合力的大小和方向。",
    (46, "#/texts/137"): "2-2 F1、F2、F3及F4是作用在刚体上的平面汇交力系，其力矢之间有如图2-14所示的关系，合力为FR。以下情况中哪几种是错误的？",
    (47, "#/texts/183"): "2-9 若选择同一平面内的三个轴x、y和z，其中x轴垂直于y轴，而z轴是任意的（图2-18），若作用在物体上的平面汇交力系满足下列方程式：",
    (47, "#/texts/195"): "2-10 三铰刚架ABC（图2-19），不计自重，仅受力F作用，铰链A反力FA的方位必须满足下列哪一种情况？",
    (47, "#/texts/200"): "2-11 钢管C搁于斜槽中，如图2-20所示，θ=60°。试问平衡时FA=Pcosθ，FB=Pcosθ，对不对？为什么？",
    (47, "#/texts/210"): "2-12 如图2-21所示，构架受力F，求杆BC所受的力FB。",
    (48, "#/texts/218"): "2-1 铆接钢板在孔A、B和C处受三个力作用，如图所示。已知F1=100N，沿铅垂方向；F2=50N，沿AB方向；F3=50N，沿水平方向。求此力系的合力。",
    (48, "#/texts/219"): "2-2 桁架的连接点如图所示，如沿OA、OB和OC方向之力分别为F1=F3=1.41kN，F2=1kN。试求钢板mnpqrs传给杆mn的力是多少？",
}

INLINE_ATOM = (
    r"(?:√\d+(?:[A-Za-zΑ-ωα-ωθμ][A-Za-z0-9Α-ωα-ωθμ']*)?"
    r"|\d+(?:\.\d+)?(?:kN|N|mm|m|rad)(?:/(?:mm|m))?"
    r"|\d+(?:\.\d+)?(?:[A-Za-zΑ-ωα-ωθμ][A-Za-z0-9Α-ωα-ωθμ']*|°)?"
    r"|[A-Za-zΑ-ωα-ωθμ][A-Za-z0-9Α-ωα-ωθμ']*)"
)
INLINE_EXPRESSION_RE = re.compile(
    rf"(?<![A-Za-z0-9])({INLINE_ATOM}(?:\s*(?:=|>|<|×)\s*{INLINE_ATOM})+)(?![A-Za-z0-9])"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def infer_figures_from_assets(out_dir: Path) -> list[dict[str, Any]]:
    asset_dir = out_dir / "assets"
    rows: list[dict[str, Any]] = []
    for path in sorted(asset_dir.glob("p*_fig_*_*.png")):
        match = FIGURE_FILE_RE.fullmatch(path.name)
        if not match:
            continue
        page = int(match.group("page"))
        label = f"图{int(match.group('chapter'))}-{int(match.group('number'))}"
        rows.append(
            {
                "label": label,
                "source_file": "",
                "physical_page": page,
                "asset_path": f"assets/{path.name}",
                "mode": "restored-from-asset",
                "picture_refs": [],
                "bbox_px": [],
            }
        )
    return rows


def resolve_input_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def resolve_asset_source(asset_path: str, metadata_path: Path, out_dir: Path) -> Path | None:
    path = Path(asset_path)
    candidates = (
        [path]
        if path.is_absolute()
        else [metadata_path.parent / path, ROOT / path, out_dir / path]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def copy_asset_rows(
    rows: list[dict[str, Any]],
    out_dir: Path,
    metadata_path: Path,
    target_subdir: str,
    key_field: str,
    required_keys: set[str] | None = None,
    copy_assets: bool = True,
) -> list[dict[str, Any]]:
    asset_dir = out_dir / target_subdir
    if copy_assets:
        asset_dir.mkdir(parents=True, exist_ok=True)
    copied: list[dict[str, Any]] = []
    for row in rows:
        key = str(row.get(key_field, ""))
        if required_keys is not None and key not in required_keys:
            continue
        if not copy_assets:
            new_row = dict(row)
            new_row.pop("asset_path", None)
            new_row.pop("asset_missing", None)
            copied.append(new_row)
            continue
        asset_path = str(row.get("asset_path", "")).strip()
        if not asset_path:
            copied.append(dict(row))
            continue
        source = resolve_asset_source(asset_path, metadata_path, out_dir)
        if source is None:
            new_row = dict(row)
            new_row["asset_missing"] = asset_path
            new_row["asset_path"] = ""
            copied.append(new_row)
            continue
        target = asset_dir / source.name
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        new_row = dict(row)
        new_row["asset_path"] = f"{target_subdir}/{target.name}"
        copied.append(new_row)
    return copied


def rebind_layout_assets(
    layout_blocks: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    equations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    figures_by_label = {str(row.get("label", "")): row for row in figures if row.get("label")}
    equations_by_id = {
        str(row.get("equation_id", "")): row for row in equations if row.get("equation_id")
    }
    rebound: list[dict[str, Any]] = []
    for block in layout_blocks:
        new_block = dict(block)
        if block.get("block_type") == "formula":
            # Equation crops are internal review evidence. They are not part of
            # the readable Markdown unless screenshot retention is explicitly
            # requested by the caller.
            new_block.pop("asset_path", None)
            match = equations_by_id.get(str(block.get("equation_id", "")))
            if match:
                for field in (
                    "asset_path",
                    "latex",
                    "latex_confidence",
                    "latex_source",
                    "latex_review_required",
                    "context",
                    "omit_from_output",
                    "omit_reason",
                ):
                    if field in match:
                        new_block[field] = match[field]
        elif block.get("block_type") == "picture":
            match = figures_by_label.get(str(block.get("label", "")))
            if match:
                new_block["asset_path"] = match.get("asset_path", "")
                new_block["figure_mode"] = match.get("mode", "")
        rebound.append(new_block)
    return rebound


def normalize_text(text: str) -> str:
    return text.replace("\ufeff", "").strip()


def latexify_identifier(token: str) -> str:
    token = token.strip()
    if not token:
        return token

    force_match = re.fullmatch(r"F([A-Za-z0-9']*)", token)
    if force_match:
        suffix = force_match.group(1)
        return "F" if not suffix else rf"F_{{{suffix}}}"

    indexed_scalar_match = re.fullmatch(r"([PGTNRW])(\d+)", token)
    if indexed_scalar_match:
        return rf"{indexed_scalar_match.group(1)}_{{{indexed_scalar_match.group(2)}}}"

    greek_match = re.fullmatch(r"([αβθμ])(\d*)", token)
    if greek_match:
        greek = GREEK_LATEX[greek_match.group(1)]
        suffix = greek_match.group(2)
        return greek if not suffix else rf"{greek}_{suffix}"

    for name in ("sin", "cos", "tan", "cot"):
        index = token.find(name)
        if index >= 0:
            prefix = token[:index]
            suffix = token[index + len(name) :]
            parts = []
            if prefix:
                parts.append(latexify_identifier(prefix))
            parts.append(rf"\{name}")
            if suffix:
                parts.append(latexify_identifier(suffix))
            return " ".join(parts)

    rendered = token
    for greek, latex in GREEK_LATEX.items():
        rendered = rendered.replace(greek, latex)
    return rendered


def latexify_inline_atom(atom: str) -> str:
    atom = re.sub(r"\s+", "", atom)

    unit_match = re.fullmatch(r"(\d+(?:\.\d+)?)(kN|N|mm|m|rad)(?:/(mm|m))?", atom)
    if unit_match:
        number, unit, denominator = unit_match.groups()
        unit_text = unit if denominator is None else f"{unit}/{denominator}"
        return rf"{number}\,\mathrm{{{unit_text}}}"

    degree_match = re.fullmatch(r"(\d+(?:\.\d+)?)°", atom)
    if degree_match:
        return rf"{degree_match.group(1)}^\circ"

    sqrt_match = re.fullmatch(r"√(\d+)(.*)", atom)
    if sqrt_match:
        suffix = latexify_identifier(sqrt_match.group(2)) if sqrt_match.group(2) else ""
        return rf"\sqrt{{{sqrt_match.group(1)}}}{suffix}"

    coefficient_match = re.fullmatch(r"(\d+(?:\.\d+)?)([A-Za-zΑ-ωα-ωθμ].*)", atom)
    if coefficient_match:
        return rf"{coefficient_match.group(1)}\,{latexify_identifier(coefficient_match.group(2))}"

    return latexify_identifier(atom)


def latexify_inline_expression(expression: str) -> str:
    parts = re.split(r"([=><×])", expression)
    rendered: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if part == "×":
            rendered.append(r"\times")
        elif part in {"=", ">", "<"}:
            rendered.append(part)
        else:
            rendered.append(latexify_inline_atom(part))
    return " ".join(rendered)


def format_inline_math(text: str) -> str:
    """Render technical symbols in prose as Markdown inline LaTeX."""

    protected: list[str] = []

    def hold(latex: str) -> str:
        index = len(protected)
        protected.append(latex)
        return f"\ue000{index}\ue001"

    # Preserve Markdown code and any existing inline-math spans.
    text = re.sub(r"`[^`]*`|\$[^$]+\$", lambda match: hold(match.group(0)), text)
    text = re.sub(r"(?<![A-Za-z0-9])([a-z]'[a-z]')(?![A-Za-z0-9])", lambda match: hold(f"${match.group(1)}$"), text)
    text = re.sub(r"(?<!\d)0(?=(?:点|xy|[ABC](?:方向)?))", "O", text)

    # Relations are kept in one math span: F=20 kN, alpha=30 degrees, P>P.
    text = INLINE_EXPRESSION_RE.sub(
        lambda match: hold(f"${latexify_inline_expression(match.group(1))}$"),
        text,
    )

    text = re.sub(
        r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?(?:kN|N|mm|m|rad)(?:/(?:mm|m))?)(?![A-Za-z0-9])",
        lambda match: hold(f"${latexify_inline_atom(match.group(1))}$"),
        text,
    )

    # Remaining symbols, point/member labels, axes, Greek letters and short
    # geometric labels become individual inline-math spans.
    symbol_patterns = (
        r"(?<![A-Za-z0-9])F[A-Za-z0-9']*(?![A-Za-z0-9])",
        r"(?<![A-Za-z0-9])[PGTNRW]\d+(?![A-Za-z0-9])",
        r"(?<![A-Za-z0-9])[αβθμ]\d*(?![A-Za-z0-9])",
        r"(?<![A-Za-z0-9])[A-Z]{1,6}(?![A-Za-z0-9])",
        r"(?<![A-Za-z0-9])[A-Z][a-z]{1,5}'?(?![A-Za-z0-9])",
        r"(?<![A-Za-z0-9])[a-z]{1,6}'?(?![A-Za-z0-9])",
    )
    for pattern in symbol_patterns:
        def replace_symbol(match: re.Match[str]) -> str:
            token = match.group(0)
            if token in {"mm", "rad"}:
                return hold(rf"$\mathrm{{{token}}}$")
            if token in {"sin", "cos", "tan", "cot"}:
                return hold(rf"$\{token}$")
            return hold(f"${latexify_identifier(token)}$")

        text = re.sub(pattern, replace_symbol, text)

    for index, value in enumerate(protected):
        text = text.replace(f"\ue000{index}\ue001", value)
    return text


def is_formula_like_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith("|"):
        return False
    if len(stripped) > 120:
        return False
    if stripped.startswith(("-", "*")) and not MATH_SYMBOL_RE.search(stripped):
        return False

    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", stripped))
    if cjk_count > 3:
        return False
    math_hits = len(MATH_SYMBOL_RE.findall(stripped))
    if cjk_count > 8 and len(stripped) > 45 and not stripped.startswith(("=", "∑", "Σ")):
        return False
    if math_hits >= 2 and cjk_count <= 12:
        return True
    if stripped.startswith(("=", "∑", "Σ")):
        return True
    if MATH_SYMBOL_RE.search(stripped):
        return cjk_count <= 4 or len(stripped) <= 36
    if re.fullmatch(r"[A-Za-z0-9,_'′\-*/().（）\s]+", stripped) and MATH_NAME_RE.search(stripped):
        operators = sum(stripped.count(item) for item in ["+", "-", "/", "*"])
        return operators >= 2
    return False


def format_formula_blocks(text: str) -> str:
    """Wrap OCR formula runs in text fences for readability."""

    output: list[str] = []
    formula_buffer: list[str] = []

    def flush_formula() -> None:
        if not formula_buffer:
            return
        if output and output[-1] != "":
            output.append("")
        output.append("```text")
        output.extend(formula_buffer)
        output.append("```")
        output.append("")
        formula_buffer.clear()

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if is_formula_like_line(line):
            formula_buffer.append(line.strip())
            continue
        flush_formula()
        output.append(format_inline_math(line))

    flush_formula()
    return "\n".join(output).strip()


def compact_for_match(text: str) -> str:
    return re.sub(r"\s+", "", text)


def equation_markdown_lines(eq: dict[str, Any], page_no: int) -> list[str]:
    if eq.get("omit_from_output"):
        return []
    equation_id = str(eq.get("equation_id", "equation"))
    asset_path = str(eq.get("asset_path", ""))
    context = str(eq.get("context", "")).strip()
    latex = normalize_text(str(eq.get("latex", "")))
    lines: list[str] = []
    if latex:
        lines.extend(["$$", latex, "$$", ""])
        if eq.get("latex_review_required"):
            lines.extend(["> 自动公式识别结果，尚未人工校对。", ""])
    if asset_path:
        lines.extend(
            [
                f"![{equation_id}]({asset_path})",
                "",
                f"*公式截图：`{equation_id}`；物理页：`{page_no}`。*",
                "",
            ]
        )
    if context:
        lines.extend([f"> 公式上下文：{context}", ""])
    return lines


def context_fragments(context: str) -> list[str]:
    compact = compact_for_match(context)
    if len(compact) < 8:
        return []
    fragments = [compact]
    if len(compact) > 24:
        fragments.extend([compact[:24], compact[-24:]])
    return [item for item in fragments if len(item) >= 8]


def choose_equation_insert_index(eq: dict[str, Any], lines: list[str], used_indexes: set[int]) -> int:
    fragments = context_fragments(str(eq.get("context", "")))
    if fragments:
        for index, line in enumerate(lines):
            compact_line = compact_for_match(line)
            if any(fragment in compact_line for fragment in fragments):
                return min(index + 1, len(lines))

    bbox = eq.get("bbox_px") or [0, 0, 0, 0]
    try:
        y_mid = (float(bbox[1]) + float(bbox[3])) / 2
    except Exception:
        y_mid = 0
    estimated = round((y_mid / DEFAULT_RENDER_HEIGHT_PX) * max(len(lines), 1))
    estimated = max(0, min(int(estimated), len(lines)))
    while estimated in used_indexes and estimated < len(lines):
        estimated += 1
    return estimated


def insert_equations_into_text(text: str, equations: list[dict[str, Any]], page_no: int) -> str:
    lines = text.splitlines()
    if not lines:
        rendered: list[str] = []
        for eq in equations:
            rendered.extend(equation_markdown_lines(eq, page_no))
        return "\n".join(rendered).strip()

    insertions: dict[int, list[str]] = defaultdict(list)
    used_indexes: set[int] = set()
    for eq in equations:
        index = choose_equation_insert_index(eq, lines, used_indexes)
        used_indexes.add(index)
        insertions[index].extend(equation_markdown_lines(eq, page_no))

    output: list[str] = []
    for index, line in enumerate(lines):
        if index in insertions:
            if output and output[-1] != "":
                output.append("")
            output.extend(insertions[index])
        output.append(line)
    if len(lines) in insertions:
        if output and output[-1] != "":
            output.append("")
        output.extend(insertions[len(lines)])
    return "\n".join(output).strip()


def render_layout_block(block: dict[str, Any]) -> list[str]:
    block_type = str(block.get("block_type", ""))
    page_no = int(block.get("physical_page", 0))

    if block_type == "text":
        text = normalize_text(str(block.get("text", "")))
        if not text:
            return []
        text = TEXT_CONTENT_OVERRIDES_BY_REF.get(
            (page_no, str(block.get("self_ref", ""))),
            text,
        )
        display_latex = TEXT_DISPLAY_LATEX_BY_REF.get(
            (page_no, str(block.get("self_ref", "")))
        )
        if display_latex:
            return ["$$", display_latex, "$$", ""]
        return [format_formula_blocks(text), ""]

    if block_type == "formula":
        if block.get("omit_from_output"):
            return []
        asset_path = str(block.get("asset_path", "")).strip()
        equation_id = str(block.get("equation_id", "") or block.get("self_ref", "") or "equation")
        context = normalize_text(str(block.get("context", "")))
        latex = normalize_text(str(block.get("latex", "")))
        text = normalize_text(str(block.get("text", "")))
        lines: list[str] = []
        if latex:
            lines.extend(["$$", latex, "$$", ""])
            if block.get("latex_review_required"):
                lines.extend(["> 自动公式识别结果，尚未人工校对。", ""])
        if asset_path:
            lines.extend(
                [
                    f"![{equation_id}]({asset_path})",
                    "",
                    f"*公式截图：`{equation_id}`；物理页：`{page_no}`。*",
                    "",
                ]
            )
            if context:
                lines.extend([f"> 公式上下文：{context}", ""])
            return lines
        if lines:
            return lines
        if text:
            return ["```text", text, "```", ""]
        return []

    if block_type == "picture":
        asset_path = str(block.get("asset_path", "")).strip()
        label = str(block.get("label", "") or block.get("self_ref", "") or "figure")
        if not asset_path:
            return []
        mode = str(block.get("figure_mode", ""))
        mode_note = f"；裁剪模式：`{mode}`" if mode and not mode.startswith("restored") else ""
        return [
            f"![{label}]({asset_path})",
            "",
            f"*{label}{mode_note}；物理页：`{page_no}`。*",
            "",
        ]

    if block_type == "table":
        text = normalize_text(str(block.get("text", "")))
        if text:
            return ["```text", text, "```", ""]
        return [f"> 表格块尚未结构化（物理页 {page_no}）。", ""]

    return []


def _layout_box(block: dict[str, Any]) -> tuple[float, float, float, float] | None:
    data = block.get("bbox")
    if not isinstance(data, dict):
        return None
    try:
        return (
            float(data["l"]),
            float(data["t"]),
            float(data["r"]),
            float(data["b"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _text_overlap_ratio(
    text_box: tuple[float, float, float, float],
    picture_box: tuple[float, float, float, float],
) -> float:
    text_l, text_t, text_r, text_b = text_box
    picture_l, picture_t, picture_r, picture_b = picture_box
    overlap_w = max(0.0, min(text_r, picture_r) - max(text_l, picture_l))
    overlap_h = max(0.0, min(text_t, picture_t) - max(text_b, picture_b))
    text_area = max(1.0, (text_r - text_l) * (text_t - text_b))
    return (overlap_w * overlap_h) / text_area


def _caption_near_picture(
    text_box: tuple[float, float, float, float],
    picture_box: tuple[float, float, float, float],
) -> bool:
    text_l, text_t, text_r, _text_b = text_box
    picture_l, _picture_t, picture_r, picture_b = picture_box
    horizontal_overlap = max(0.0, min(text_r, picture_r) - max(text_l, picture_l))
    horizontal_ratio = horizontal_overlap / max(1.0, text_r - text_l)
    gap_below_picture = picture_b - text_t
    return horizontal_ratio >= 0.5 and 0 <= gap_below_picture <= 45


def filter_page_layout_noise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicated OCR labels inside inserted figures and scan footers."""

    picture_boxes = [
        box
        for row in rows
        if row.get("block_type") == "picture" and row.get("asset_path")
        if (box := _layout_box(row)) is not None
    ]
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if row.get("block_type") != "text":
            filtered.append(row)
            continue

        text = normalize_text(str(row.get("text", "")))
        box = _layout_box(row)
        if not text:
            continue
        if "bzfxw.com" in text.lower():
            continue
        if box is not None and box[1] <= 80 and len(text) <= 160:
            continue
        if box is not None and len(text) <= 120:
            if any(_text_overlap_ratio(box, picture_box) >= 0.8 for picture_box in picture_boxes):
                continue
        compact_text = re.sub(r"\s+", "", text)
        if box is not None and re.fullmatch(r"(?:图\d+-\d+|题\d+-\d+图)", compact_text):
            if any(_caption_near_picture(box, picture_box) for picture_box in picture_boxes):
                continue
        filtered.append(row)
    return filtered


def generate_markdown_from_layout(
    blocks: list[dict[str, Any]],
    output_path: Path,
    title: str,
) -> None:
    blocks_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for block in blocks:
        try:
            blocks_by_page[int(block["physical_page"])].append(block)
        except Exception:
            continue

    for rows in blocks_by_page.values():
        rows.sort(
            key=lambda row: (
                int(row.get("sequence_no", 0)) or 10**9,
                -float(row.get("bbox", {}).get("t", 0)),
                float(row.get("bbox", {}).get("l", 0)),
            )
        )
        rows[:] = filter_page_layout_noise(rows)

    lines: list[str] = [
        f"# {title}",
        "",
        "> 本文件由 docling layout block 顺序生成；正文、公式、图片按 docling 版面项的阅读顺序输出。",
        "",
        "## 生成说明",
        "",
        "- 文本来源：docling text blocks",
        "- 插图来源：docling picture blocks + 图题裁剪资产",
        "- 公式来源：docling FormulaItem blocks + 已校对 LaTeX；成品默认不嵌入公式截图",
        "- 当前重点：保留真实版面块顺序，减少后处理插入启发式",
        "",
    ]

    for page_no in sorted(blocks_by_page):
        lines.extend([f"## Page {page_no}", ""])
        for block in blocks_by_page[page_no]:
            lines.extend(render_layout_block(block))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def generate_markdown_fallback(
    pages: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    equations: list[dict[str, Any]],
    output_path: Path,
    title: str,
) -> None:
    figures_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in figures:
        try:
            figures_by_page[int(row["physical_page"])].append(row)
        except Exception:
            continue
    for rows in figures_by_page.values():
        rows.sort(key=lambda item: (item.get("bbox_px") or [0, 0, 0, 0])[1])

    equations_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in equations:
        try:
            equations_by_page[int(row["physical_page"])].append(row)
        except Exception:
            continue
    for rows in equations_by_page.values():
        rows.sort(key=lambda item: (item.get("bbox_px") or [0, 0, 0, 0])[1])

    lines: list[str] = [
        f"# {title}",
        "",
        "> 本文件由 cleaned OCR 语料生成，并插入当前已裁剪的图题图片和公式截图。缺少 layout blocks 时使用此兼容路径。",
        "",
        "## 生成说明",
        "",
        "- 文本来源：`llm_corpus/docs_mechanics_corpus_clean/pages.jsonl`",
        "- 插图来源：docling 图题定位裁剪结果",
        "- 公式来源：docling `FormulaItem` + 已校对 LaTeX；成品默认不嵌入公式截图",
        "",
    ]

    for page in pages:
        page_no = int(page["page"])
        text = normalize_text(str(page.get("text", "")))
        if not text and page_no not in figures_by_page and page_no not in equations_by_page:
            continue

        lines.extend([f"## Page {page_no}", ""])

        for fig in figures_by_page.get(page_no, []):
            label = str(fig.get("label", "figure"))
            asset_path = str(fig.get("asset_path", ""))
            mode = str(fig.get("mode", ""))
            mode_note = f"；裁剪模式：`{mode}`" if mode and not mode.startswith("restored") else ""
            lines.extend(
                [
                    f"![{label}]({asset_path})",
                    "",
                    f"*{label}{mode_note}；物理页：`{page_no}`。*",
                    "",
                ]
            )

        if text:
            formatted_text = format_formula_blocks(text)
            page_equations = equations_by_page.get(page_no, [])
            if page_equations:
                formatted_text = insert_equations_into_text(formatted_text, page_equations, page_no)
            lines.extend([formatted_text, ""])
        elif equations_by_page.get(page_no):
            lines.extend([insert_equations_into_text("", equations_by_page[page_no], page_no), ""])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_qa_report(
    *,
    pages: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    equations: list[dict[str, Any]],
    layout_blocks: list[dict[str, Any]],
    output_path: Path,
    title: str,
) -> None:
    non_empty_pages = sum(1 for page in pages if str(page.get("text", "")).strip())
    figure_pages = sorted({int(row["physical_page"]) for row in figures if "physical_page" in row})
    equation_pages = sorted({int(row["physical_page"]) for row in equations if "physical_page" in row})
    block_pages = sorted({int(row["physical_page"]) for row in layout_blocks if "physical_page" in row})
    block_counts: dict[str, int] = {}
    for block in layout_blocks:
        block_type = str(block.get("block_type", "unknown"))
        block_counts[block_type] = block_counts.get(block_type, 0) + 1
    if layout_blocks:
        retained_equation_blocks = [
            block
            for block in layout_blocks
            if block.get("block_type") == "formula" and not block.get("omit_from_output")
        ]
        omitted_equations = sum(
            1
            for block in layout_blocks
            if block.get("block_type") == "formula" and block.get("omit_from_output")
        )
        figures_inserted = sum(
            1 for block in layout_blocks if block.get("block_type") == "picture" and block.get("asset_path")
        )
        equations_inserted = sum(
            1
            for block in retained_equation_blocks
            if block.get("latex") or block.get("asset_path") or block.get("text")
        )
        equations_with_latex = sum(
            1 for block in retained_equation_blocks if block.get("latex")
        )
        equations_screenshot_only = sum(
            1
            for block in retained_equation_blocks
            if block.get("asset_path") and not block.get("latex")
        )
        equations_review_required = sum(
            1
            for block in retained_equation_blocks
            if block.get("latex") and block.get("latex_review_required") is True
        )
        equations_reviewed = sum(
            1
            for block in retained_equation_blocks
            if block.get("latex") and block.get("latex_review_required") is False
        )
    else:
        retained_equations = [row for row in equations if not row.get("omit_from_output")]
        omitted_equations = sum(1 for row in equations if row.get("omit_from_output"))
        figures_inserted = len(figures)
        equations_inserted = sum(
            1 for row in retained_equations if row.get("latex") or row.get("asset_path")
        )
        equations_with_latex = sum(1 for row in retained_equations if row.get("latex"))
        equations_screenshot_only = sum(
            1 for row in retained_equations if row.get("asset_path") and not row.get("latex")
        )
        equations_review_required = sum(
            1
            for row in retained_equations
            if row.get("latex") and row.get("latex_review_required") is True
        )
        equations_reviewed = sum(
            1
            for row in retained_equations
            if row.get("latex") and row.get("latex_review_required") is False
        )
    picture_blocks_without_asset = max(0, block_counts.get("picture", 0) - figures_inserted)

    lines = [
        f"# {title} QA Report",
        "",
        f"- generation_mode: {'layout_blocks' if layout_blocks else 'clean_corpus_fallback'}",
        f"- pages_total: {len(pages) if pages else len(block_pages)}",
        f"- pages_non_empty: {non_empty_pages if pages else 'n/a'}",
        f"- layout_blocks: {len(layout_blocks)}",
        f"- layout_block_counts: {block_counts}",
        f"- figures_inserted: {figures_inserted}",
        f"- picture_blocks_without_asset: {picture_blocks_without_asset}",
        f"- equations_inserted: {equations_inserted}",
        f"- equations_with_latex: {equations_with_latex}",
        f"- equations_screenshot_only: {equations_screenshot_only}",
        f"- equations_omitted_as_duplicate_or_false_positive: {omitted_equations}",
        f"- equations_review_required: {equations_review_required}",
        f"- equations_reviewed: {equations_reviewed}",
        f"- figure_metadata_rows: {len(figures)}",
        f"- equation_metadata_rows: {len(equations)}",
        f"- figure_pages: {figure_pages[0] if figure_pages else 'n/a'}-{figure_pages[-1] if figure_pages else 'n/a'}",
        f"- equation_pages: {equation_pages[0] if equation_pages else 'n/a'}-{equation_pages[-1] if equation_pages else 'n/a'}",
        f"- layout_pages: {block_pages[0] if block_pages else 'n/a'}-{block_pages[-1] if block_pages else 'n/a'}",
        "",
        "## Known Limitations",
        "",
        "- 当前插图只覆盖已完成 docling 图题裁剪的页段。",
        "- 自动公式 OCR 结果必须结合截图审核；未审核结果会设置 `latex_review_required: true`。",
        "- 表格尚未独立输出到 `tables.jsonl`。",
        "- layout block 顺序来自 docling 的结构化结果；复杂双栏、跨页图表仍需要页面级 QA。",
        "- 扫描页 OCR 仍可能存在错字、断行和表格线性化问题。",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-root",
        default="llm_corpus/document_corpus_clean",
        help="Clean corpus directory containing pages.jsonl.",
    )
    parser.add_argument(
        "--layout-blocks-jsonl",
        default="output/document/layout_blocks.jsonl",
        help="Optional docling layout block JSONL from export_docling_layout_blocks.py.",
    )
    parser.add_argument(
        "--figures-jsonl",
        default="output/document/figures.jsonl",
        help="Optional figure metadata JSONL from the crop pipeline.",
    )
    parser.add_argument(
        "--out-dir",
        default="output/document",
        help="Output directory for readable Markdown and copied assets.",
    )
    parser.add_argument(
        "--equations-jsonl",
        default="output/document/equations.jsonl",
        help="Optional equation metadata JSONL generated by equation crop pipeline.",
    )
    parser.add_argument(
        "--keep-equation-screenshots",
        action="store_true",
        help="Copy and embed equation crop images. The default output is LaTeX-only.",
    )
    parser.add_argument("--title", default="Readable PDF Document")
    parser.add_argument(
        "--markdown-filename",
        default="document.md",
        help="Filename for the generated readable Markdown document.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = resolve_input_path(args.out_dir)
    corpus_root = resolve_input_path(args.corpus_root)
    figures_path = resolve_input_path(args.figures_jsonl)
    equations_path = resolve_input_path(args.equations_jsonl)
    layout_blocks_path = resolve_input_path(args.layout_blocks_jsonl)

    pages = read_jsonl(corpus_root / "pages.jsonl")
    source_figures = read_jsonl(figures_path)
    source_equations = read_jsonl(equations_path)
    layout_blocks = read_jsonl(layout_blocks_path)

    if layout_blocks:
        required_figure_labels = {
            str(block.get("label", ""))
            for block in layout_blocks
            if block.get("block_type") == "picture" and block.get("label")
        }
        required_equation_ids = {
            str(block.get("equation_id", ""))
            for block in layout_blocks
            if block.get("block_type") == "formula" and block.get("equation_id")
        }
    else:
        required_figure_labels = None
        required_equation_ids = None

    figures = copy_asset_rows(
        source_figures,
        out_dir,
        figures_path,
        "assets",
        "label",
        required_figure_labels,
    )
    if not figures and not layout_blocks:
        figures = infer_figures_from_assets(out_dir)
    equations = copy_asset_rows(
        source_equations,
        out_dir,
        equations_path,
        "equations",
        "equation_id",
        required_equation_ids,
        copy_assets=args.keep_equation_screenshots,
    )
    if not args.keep_equation_screenshots:
        missing_latex = [
            str(row.get("equation_id", "equation"))
            for row in equations
            if not row.get("omit_from_output") and not normalize_text(str(row.get("latex", "")))
        ]
        if missing_latex:
            joined = ", ".join(missing_latex)
            raise SystemExit(
                "LaTeX-only output requires LaTeX for every retained formula block. "
                f"Missing: {joined}"
            )
    layout_blocks = rebind_layout_assets(layout_blocks, figures, equations)

    md_path = out_dir / args.markdown_filename
    qa_path = out_dir / "qa_report.md"
    figures_out = out_dir / "figures.jsonl"
    equations_out = out_dir / "equations.jsonl"

    if layout_blocks:
        generate_markdown_from_layout(layout_blocks, md_path, args.title)
    else:
        if not pages:
            raise SystemExit(
                f"No layout blocks found at {ROOT / args.layout_blocks_jsonl} and no pages found at {corpus_root / 'pages.jsonl'}"
            )
        generate_markdown_fallback(pages, figures, equations, md_path, args.title)

    write_qa_report(
        pages=pages,
        figures=figures,
        equations=equations,
        layout_blocks=layout_blocks,
        output_path=qa_path,
        title=args.title,
    )
    with figures_out.open("w", encoding="utf-8") as handle:
        for row in figures:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with equations_out.open("w", encoding="utf-8") as handle:
        for row in equations:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(md_path)
    print(qa_path)
    print(figures_out)
    print(equations_out)
    print(f"pages={len(pages)} figures={len(figures)} equations={len(equations)} layout_blocks={len(layout_blocks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
