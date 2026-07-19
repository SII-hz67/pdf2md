"""Build readable Markdown from generic Docling paper output.

The module deliberately contains no document-specific corrections. It keeps
Docling's reading order, crops detected pictures from the source PDF, inserts
formula LaTeX produced by the configured OCR model, restores common inline
mathematical notation, and detects epigraph/attribution pairs.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageOps
from pypdf import PdfReader


IMAGE_PLACEHOLDER = "<!-- image -->"
FORMULA_PLACEHOLDER = "<!-- formula-not-decoded -->"
UNRESOLVED_FORMULA_PREFIX = "<!-- formula-unresolved:"
GREEK_LATEX = {
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "ε": r"\epsilon",
    "ϵ": r"\epsilon",
    "θ": r"\theta",
    "λ": r"\lambda",
    "μ": r"\mu",
    "π": r"\pi",
    "ρ": r"\rho",
    "σ": r"\sigma",
    "τ": r"\tau",
    "φ": r"\phi",
    "ϕ": r"\phi",
    "ω": r"\omega",
    "ℓ": r"\ell",
    "Δ": r"\Delta",
    "Σ": r"\Sigma",
}


@dataclass
class BuildStats:
    pages_expected: int = 0
    pages_observed: int = 0
    pages_missing: list[int] = field(default_factory=list)
    pictures_detected: int = 0
    pictures_embedded: int = 0
    picture_placeholder_mismatch: int = 0
    formulas_detected: int = 0
    formulas_decoded: int = 0
    formulas_unresolved: int = 0
    formulas_sanitized: int = 0
    formulas_suspicious: int = 0
    formula_placeholder_mismatch: int = 0
    structure_fixes: int = 0
    list_continuations_repaired: int = 0
    references_detected: int = 0
    reference_fixes: int = 0
    reference_hyphens_restored: int = 0
    reference_issues: int = 0
    epigraphs_formatted: int = 0
    inline_math_spans: int = 0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def rows_of_type(rows: list[dict[str, Any]], block_type: str) -> list[dict[str, Any]]:
    selected = [row for row in rows if row.get("block_type") == block_type]
    return sorted(
        selected,
        key=lambda row: (
            int(row.get("sequence_no", 0)),
            int(row.get("physical_page", 0)),
            int(row.get("page_sequence_no", 0)),
        ),
    )


def audit_page_coverage(
    layout_rows: list[dict[str, Any]],
    total_pages: int,
    page_range: tuple[int, int] | None = None,
) -> tuple[int, int, list[int]]:
    start, end = page_range or (1, total_pages)
    expected = set(range(start, min(end, total_pages) + 1))
    observed = {
        int(row.get("physical_page", 0))
        for row in layout_rows
        if int(row.get("physical_page", 0)) in expected
    }
    missing = sorted(expected - observed)
    return len(expected), len(observed), missing


def crop_pictures(
    pdf_path: Path,
    pictures: list[dict[str, Any]],
    assets_dir: Path,
    scale: float = 2.5,
    padding_points: float = 4.0,
) -> list[Path]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(str(pdf_path))
    output_paths: list[Path] = []
    try:
        for index, row in enumerate(pictures, start=1):
            page_no = int(row["physical_page"])
            bbox = row["bbox"]
            page_size = row["page_size"]
            page = pdf[page_no - 1]
            rendered = page.render(scale=scale).to_pil().convert("RGB")
            page.close()

            left = max(0.0, float(bbox["l"]) - padding_points)
            right = min(float(page_size["width"]), float(bbox["r"]) + padding_points)
            top_pdf = min(float(page_size["height"]), float(bbox["t"]) + padding_points)
            bottom_pdf = max(0.0, float(bbox["b"]) - padding_points)
            crop_box = (
                round(left * scale),
                round((float(page_size["height"]) - top_pdf) * scale),
                round(right * scale),
                round((float(page_size["height"]) - bottom_pdf) * scale),
            )
            crop = rendered.crop(crop_box)
            output_path = assets_dir / f"figure_{index:03d}_p{page_no:03d}.png"
            crop.save(output_path, optimize=True)
            output_paths.append(output_path)
    finally:
        pdf.close()
    return output_paths


def replace_picture_placeholders(
    markdown: str,
    image_paths: list[Path],
    stats: BuildStats,
) -> str:
    placeholder_count = markdown.count(IMAGE_PLACEHOLDER)
    stats.picture_placeholder_mismatch = abs(placeholder_count - len(image_paths))
    for index, image_path in enumerate(image_paths[:placeholder_count], start=1):
        replacement = f"![Figure {index} from the source paper]({image_path.as_posix()})"
        markdown = markdown.replace(IMAGE_PLACEHOLDER, replacement, 1)
        stats.pictures_embedded += 1
    return markdown


def normalize_latex(value: str) -> str:
    latex = value.strip()
    for prefix, suffix in (("$$", "$$"), (r"\[", r"\]"), ("$", "$")):
        if latex.startswith(prefix) and latex.endswith(suffix):
            latex = latex[len(prefix) : -len(suffix)].strip()
            break
    if latex.startswith("<formula>") and latex.endswith("</formula>"):
        latex = latex[len("<formula>") : -len("</formula>")].strip()
    return latex


def raw_formula_latex(row: dict[str, Any]) -> str:
    return normalize_latex(str(row.get("latex") or row.get("text") or ""))


def formula_rows_with_pdf_text(
    pdf_path: Path,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach native PDF text from each formula box for OCR cross-checking."""

    enriched: list[dict[str, Any]] = []
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        for row in rows:
            current = dict(row)
            bbox = row.get("bbox") or {}
            page_number = int(row.get("physical_page", 0) or 0)
            pdf_text = ""
            if 1 <= page_number <= len(pdf) and all(
                key in bbox for key in ("l", "b", "r", "t")
            ):
                page = pdf[page_number - 1]
                text_page = None
                try:
                    text_page = page.get_textpage()
                    page_size = row.get("page_size") or {}
                    page_width = float(page_size.get("width", bbox["r"]))
                    page_height = float(page_size.get("height", bbox["t"]))
                    pdf_text = text_page.get_text_bounded(
                        max(0.0, float(bbox["l"]) - 2.0),
                        max(0.0, float(bbox["b"]) - 2.0),
                        min(page_width, float(bbox["r"]) + 12.0),
                        min(page_height, float(bbox["t"]) + 2.0),
                    )
                except Exception:
                    pdf_text = ""
                finally:
                    if text_page is not None and hasattr(text_page, "close"):
                        text_page.close()
                    if hasattr(page, "close"):
                        page.close()
            current["pdf_text"] = pdf_text
            enriched.append(current)
    finally:
        if hasattr(pdf, "close"):
            pdf.close()
    return enriched


def _best_pdf_word(
    value: str,
    pdf_words: list[str],
    *,
    trim_leading_math_symbol: bool = False,
) -> str | None:
    compact = value.casefold()
    candidates: list[tuple[float, int, int, str]] = []
    for position, word in enumerate(pdf_words):
        candidate = word.casefold()
        if (
            trim_leading_math_symbol
            and
            len(compact) >= 4
            and candidate.endswith(compact)
            and len(candidate) - len(compact) <= 2
        ):
            candidates.append(
                (
                    1.0,
                    int(word[:1].isupper() == value[:1].isupper()),
                    -position,
                    word[-len(value) :],
                )
            )
            continue
        if (
            len(compact) >= 5
            and candidate.startswith(compact)
            and len(candidate) - len(compact) <= 2
        ):
            candidates.append((1.0, 1, -position, value))
            continue
        if abs(len(candidate) - len(compact)) > 3:
            continue
        ratio = SequenceMatcher(None, compact, candidate).ratio()
        if ratio >= 0.78 or (ratio >= 0.72 and compact[:1] == candidate[:1]):
            candidates.append(
                (
                    ratio,
                    int(word[:1].isupper() == value[:1].isupper()),
                    -position,
                    word,
                )
            )
    if not candidates:
        return None
    return max(candidates)[3]


def restore_formula_words_from_pdf(latex: str, pdf_text: str) -> tuple[str, int]:
    """Use native PDF words to repair formula OCR labels without guessing math."""

    pdf_words = re.findall(r"[A-Za-z]{2,}", pdf_text)
    if not pdf_words:
        return latex, 0
    fixes = 0

    def replace_spaced_word(match: re.Match[str]) -> str:
        nonlocal fixes
        compact = "".join(match.group(0).split())
        before = latex[max(0, match.start() - 12) : match.start()]
        in_script = re.search(r"[_^]\s*\{\s*$", before) is not None
        replacement = _best_pdf_word(
            compact,
            pdf_words,
            trim_leading_math_symbol=in_script,
        )
        if replacement is None:
            return match.group(0)
        fixes += 1
        return rf"\mathrm{{{replacement}}}"

    value = re.sub(r"(?<![A-Za-z\\])[A-Za-z](?:\s+[A-Za-z]){2,}", replace_spaced_word, latex)

    def replace_text_words(match: re.Match[str]) -> str:
        nonlocal fixes
        content = match.group(1)
        verified = 0

        def replace_word(word_match: re.Match[str]) -> str:
            nonlocal fixes, verified
            word = word_match.group(0)
            replacement = _best_pdf_word(word, pdf_words)
            if replacement is None:
                if word.isupper() and 2 <= len(word) <= 4:
                    verified += 1
                    return word
                fixes += 1
                return ""
            verified += 1
            if replacement == word:
                return word
            fixes += 1
            return replacement

        repaired = re.sub(r"[A-Za-z]{2,}", replace_word, content)
        repaired = " ".join(repaired.split())
        if not repaired or verified == 0:
            fixes += 1
            return ""
        return rf"\text {{{repaired}}}"

    value = re.sub(r"\\text\s*\{([^{}]*)\}", replace_text_words, value)

    compact_pdf = re.sub(r"[^A-Za-z0-9]", "", pdf_text).casefold()

    def join_letter_digit(match: re.Match[str]) -> str:
        nonlocal fixes
        joined = match.group(1) + match.group(2)
        if joined.casefold() not in compact_pdf:
            return match.group(0)
        fixes += 1
        return joined

    value = re.sub(r"\b([A-Za-z])\s+(\d)\b", join_letter_digit, value)
    return value, fixes


def formula_is_suspicious(latex: str, pdf_text: str = "") -> bool:
    if not latex:
        return False
    if latex.count("{") != latex.count("}"):
        return True
    # Formula OCR occasionally absorbs a neighboring prose fragment as
    # individually spaced letters. Keep the source text, but force QA review.
    spaced_word = re.search(r"(?:\\\s*)?[A-Za-z](?:\s+[A-Za-z]){2,}", latex)
    repeated_escaped_space = len(re.findall(r"\\\s", latex)) >= 8
    alignment_debris = bool(
        re.search(r"^\s*&|&\s*$|\\\\\s*&\s*[,.;:-]?\s*\\\\\s*$", latex)
    )
    unverified_text = False
    if pdf_text:
        pdf_words = re.findall(r"[A-Za-z]{2,}", pdf_text)
        for content in re.findall(r"\\text\s*\{([^{}]*)\}", latex):
            for word in re.findall(r"[A-Za-z]{2,}", content):
                if (
                    _best_pdf_word(word, pdf_words) is None
                    and not (word.isupper() and 2 <= len(word) <= 4)
                ):
                    unverified_text = True
                    break
            if unverified_text:
                break
    return bool(
        spaced_word
        or repeated_escaped_space
        or alignment_debris
        or unverified_text
        or "formula-not-decoded" in latex
    )


def sanitize_formula_latex(latex: str, pdf_text: str = "") -> tuple[str, bool]:
    """Repair OCR noise using generic structure and native PDF text evidence."""

    value = normalize_latex(latex)
    original = value

    # Strip short styled fragments and alignment tokens hallucinated around a
    # display equation. The remaining relation must contain an equals sign.
    value = re.sub(
        r"^\\(?:emph|text)\s*\{\s*[A-Za-z](?:\s+[A-Za-z]){1,3}\s*\}"
        r"\s*\\quad\s*&\s*(?=.*=)",
        "",
        value,
    )
    value = re.sub(r"^\s*&\s*[,.;:-]?\s*&\s*", "", value)
    value = re.sub(r"\s*\\\\\s*&\s*[,.;:-]?\s*\\\\\s*$", "", value)

    value, _word_fixes = restore_formula_words_from_pdf(value, pdf_text)
    value = re.sub(
        r"(\\(?:mathrm|text)\s*\{[^{}]*\})\s*(?=\\(?:mathrm|text)\s*\{)",
        r"\1\\ ",
        value,
    )
    value = re.sub(r"(?<=\d)\s+(?=\d)", "", value)

    leading_symbols = {
        "∇": r"\nabla",
        "∑": r"\sum",
        "π": r"\pi",
    }
    first_source_char = pdf_text.lstrip()[:1]
    first_command = leading_symbols.get(first_source_char)
    if first_command and first_command in value:
        value = value[value.index(first_command) :]

    if not re.search(r"\\begin\s*\{(?:aligned|array|matrix|cases)\}", value):
        value = value.replace(r"\\", " ")
    value = re.sub(r"(?:\\\s+){2,}", r"\ ", value)
    value = re.sub(r"[ \t]{2,}", " ", value)
    value = re.sub(r"(?:\\\s*)+$", "", value).rstrip()

    # When native PDF text confirms an equation number, it is authoritative
    # evidence that OCR content after that number is adjacent-page debris.
    number_match = re.search(r"\(\s*(\d+)\s*\)\s*$", pdf_text)
    if number_match:
        number = number_match.group(1)
        digit_pattern = r"\s*".join(re.escape(char) for char in number)
        tag_matches = list(re.finditer(rf"\(\s*{digit_pattern}\s*\)", value))
        if tag_matches:
            prefix = value[: tag_matches[-1].start()].rstrip()
            prefix = re.sub(r"(?:\s*&)+\s*$", "", prefix).rstrip()
            prefix = re.sub(r"(?:\\(?:quad|qquad)|\\\s*)+\s*$", "", prefix).rstrip()
            value = f"{prefix} \\qquad ({number})"
        else:
            value = f"{value.rstrip()} \\qquad ({number})"

    trailing = re.search(
        r"(?P<formula>.*?)\s*\\(?:quad|qquad)\s+(?P<tail>.+)$",
        value,
        re.DOTALL,
    )
    if trailing and formula_is_suspicious(trailing.group("tail")):
        value = trailing.group("formula").rstrip()
    return value, value != original


def formula_latex(row: dict[str, Any]) -> str:
    return sanitize_formula_latex(
        raw_formula_latex(row),
        str(row.get("pdf_text") or ""),
    )[0]


def replace_decoded_formula(markdown: str, raw_latex: str, clean_latex: str) -> str:
    if not raw_latex or raw_latex == clean_latex:
        return markdown
    wrappers = (
        (f"$${raw_latex}$$", f"$${clean_latex}$$"),
        (f"$$\n{raw_latex}\n$$", f"$$\n{clean_latex}\n$$"),
    )
    for source, target in wrappers:
        if source in markdown:
            return markdown.replace(source, target, 1)
    return markdown


def replace_formula_placeholders(
    markdown: str,
    formulas: list[dict[str, Any]],
    stats: BuildStats,
) -> str:
    placeholder_count = markdown.count(FORMULA_PLACEHOLDER)
    for row in formulas:
        raw_latex = raw_formula_latex(row)
        clean_latex, changed = sanitize_formula_latex(
            raw_latex,
            str(row.get("pdf_text") or ""),
        )
        if changed:
            stats.formulas_sanitized += 1
            markdown = replace_decoded_formula(markdown, raw_latex, clean_latex)
    stats.formulas_suspicious = sum(
        1
        for row in formulas
        if formula_is_suspicious(
            formula_latex(row),
            str(row.get("pdf_text") or ""),
        )
    )
    stats.formula_placeholder_mismatch = (
        0 if placeholder_count == 0 else abs(placeholder_count - len(formulas))
    )
    for index in range(placeholder_count):
        row = formulas[index] if index < len(formulas) else {}
        latex = formula_latex(row)
        if latex:
            replacement = f"$$\n{latex}\n$$"
            stats.formulas_decoded += 1
        else:
            replacement = f"{UNRESOLVED_FORMULA_PREFIX} formula_{index + 1:03d} -->"
            stats.formulas_unresolved += 1
        markdown = markdown.replace(FORMULA_PLACEHOLDER, replacement, 1)

    # Docling's serializer can already emit decoded formulas, so formula rows
    # may outnumber unresolved placeholders. Count those as decoded metadata.
    if placeholder_count == 0:
        stats.formulas_decoded = sum(1 for row in formulas if formula_latex(row))
        stats.formulas_unresolved = len(formulas) - stats.formulas_decoded
    elif len(formulas) > placeholder_count:
        remaining = formulas[placeholder_count:]
        stats.formulas_decoded += sum(1 for row in remaining if formula_latex(row))
        stats.formulas_unresolved += sum(1 for row in remaining if not formula_latex(row))
    return markdown


def _looks_like_attribution(value: str) -> tuple[str, str] | None:
    text = " ".join(value.strip().split())
    if len(text) > 120 or text.count(",") != 1 or any(mark in text for mark in ("[", "]", ":")):
        return None
    author, title = (part.strip() for part in text.split(",", 1))
    author_words = author.split()
    title_words = title.split()
    if not 2 <= len(author_words) <= 6 or not 2 <= len(title_words) <= 12:
        return None
    capitalized = sum(
        1
        for word in author_words
        if word[:1].isupper() or (len(word) == 2 and word.endswith("."))
    )
    if capitalized < 2 or title.endswith(('.', '!', '?')):
        return None
    return author, title


def format_epigraphs(markdown: str) -> tuple[str, int]:
    """Format a heading + quotation + author/title sequence as an epigraph."""

    blocks = markdown.split("\n\n")
    formatted = 0
    index = 0
    while index + 2 < len(blocks):
        heading = blocks[index].strip()
        quotation = blocks[index + 1].strip()
        attribution = blocks[index + 2].strip()
        parsed = _looks_like_attribution(attribution)
        quote_is_candidate = (
            60 <= len(quotation) <= 1200
            and not quotation.startswith(("#", "!", ">", "Fig.", "Figure ", "Table "))
            and quotation.endswith((".", "!", "?", '”', '"'))
        )
        if heading.startswith("#") and quote_is_candidate and parsed:
            author, title = parsed
            quote_lines = [f"> {line}" if line else ">" for line in quotation.splitlines()]
            blocks[index + 1] = "\n".join(quote_lines)
            blocks[index + 2] = f"> — {author}, *{title}*"
            formatted += 1
            index += 3
            continue
        index += 1
    return "\n\n".join(blocks), formatted


def normalize_paper_structure(markdown: str) -> tuple[str, int]:
    """Normalize common paper front-matter without using document names."""

    blocks = markdown.split("\n\n")
    fixes = 0
    if len(blocks) >= 2 and re.fullmatch(r"\s*\d{1,4}\s*", blocks[0]) and blocks[1].lstrip().startswith("#"):
        blocks.pop(0)
        fixes += 1

    heading_names = {
        "abstract": "Abstract",
        "index terms": "Index Terms",
        "keywords": "Keywords",
    }
    normalized: list[str] = []
    pattern = re.compile(
        r"^(Abstract|Index Terms|Keywords)\s*[-–—:]\s*(.+)$",
        re.IGNORECASE | re.DOTALL,
    )
    for block in blocks:
        match = pattern.match(block.strip())
        if match:
            heading = heading_names[match.group(1).lower()]
            normalized.extend([f"## {heading}", match.group(2).strip()])
            fixes += 1
        else:
            normalized.append(block)
    return "\n\n".join(normalized), fixes


def repair_split_list_continuations(
    markdown: str,
    layout_rows: list[dict[str, Any]],
) -> tuple[str, int]:
    """Join list items split across a column or physical page boundary.

    Docling's document tree preserves the continuation text, but its Markdown
    serializer can assign that continuation an unrelated ordered-list number.
    Use the source geometry to identify an item that runs from the bottom of a
    column to the top of the next column/page. The exact layout text must also
    occur in Markdown without a new citation marker, which keeps genuine list
    items and ordinary numbered lists untouched.
    """

    text_rows = sorted(
        (row for row in layout_rows if str(row.get("text", "")).strip()),
        key=lambda row: int(row.get("sequence_no", 0)),
    )
    repaired = 0
    for previous, current in zip(text_rows, text_rows[1:]):
        if str(previous.get("docling_type", "")).lower() != "listitem":
            continue
        previous_page = int(previous.get("physical_page", 0))
        current_page = int(current.get("physical_page", 0))
        previous_text = " ".join(str(previous.get("text", "")).strip().split())
        current_text = " ".join(str(current.get("text", "")).strip().split())
        previous_bbox = previous.get("bbox") or {}
        current_bbox = current.get("bbox") or {}
        page_size = previous.get("page_size") or current.get("page_size") or {}
        page_height = float(page_size.get("height", 0) or 0)
        page_width = float(page_size.get("width", 0) or 0)
        if not page_height or not page_width:
            continue
        at_column_boundary = (
            float(previous_bbox.get("b", page_height)) <= page_height * 0.15
            and float(current_bbox.get("t", 0)) >= page_height * 0.85
        )
        same_page_next_column = (
            current_page == previous_page
            and float(previous_bbox.get("r", page_width)) <= page_width * 0.55
            and float(current_bbox.get("l", 0)) >= page_width * 0.45
        )
        next_page = current_page == previous_page + 1
        if not at_column_boundary or not (same_page_next_column or next_page):
            continue

        previous_tail = previous_text[-min(100, len(previous_text)) :]
        pattern = re.compile(
            re.escape(previous_tail)
            + r"(?:[ \t]*\n)+(?:[ \t]*(?:\d+\.[ \t]+|-[ \t]+))?"
            + re.escape(current_text)
        )
        separator = "" if previous_text.endswith("-") else " "
        markdown, substitutions = pattern.subn(
            previous_tail + separator + current_text,
            markdown,
            count=1,
        )
        repaired += substitutions
    return markdown, repaired


REFERENCE_HEADING = re.compile(r"(?im)^#{1,6}[ \t]+references[ \t]*$")
REFERENCE_ENTRY = re.compile(r"^-\s+\[(\d+)\]\s+(.+)$")
DIACRITIC_MARKS = {
    "´": "\N{COMBINING ACUTE ACCENT}",
    "¨": "\N{COMBINING DIAERESIS}",
    "`": "\N{COMBINING GRAVE ACCENT}",
    "ˇ": "\N{COMBINING CARON}",
}
HARD_HYPHEN_PREFIXES = {"cross", "low", "ok", "self", "write"}


def restore_reference_hyphen_candidates(
    markdown: str,
    candidates: list[tuple[str, str]],
) -> tuple[str, int]:
    """Restore only strongly supported hard hyphens from PDF line breaks."""

    heading = REFERENCE_HEADING.search(markdown)
    if not heading:
        return markdown, 0
    following_heading = re.search(r"(?m)^#{1,6}[ \t]+\S", markdown[heading.end() :])
    body_end = (
        heading.end() + following_heading.start()
        if following_heading
        else len(markdown)
    )
    body = markdown[heading.end() : body_end]
    restored = 0
    for left, right in candidates:
        merged = left + right
        if not re.search(rf"\b{re.escape(merged)}\b", body):
            continue
        strong_evidence = (
            left.lower() in HARD_HYPHEN_PREFIXES
            or (left[:1].isupper() and right[:1].isupper())
            or (
                len(left) >= 6
                and len(right) >= 5
                and re.search(rf"-\b{re.escape(merged)}\b", body) is not None
            )
        )
        if not strong_evidence:
            continue
        body, count = re.subn(
            rf"\b{re.escape(merged)}\b",
            f"{left}-{right}",
            body,
        )
        restored += count
    return markdown[: heading.end()] + body + markdown[body_end:], restored


def restore_reference_hyphens_from_pdf(
    markdown: str,
    pdf_path: Path,
    layout_rows: list[dict[str, Any]],
) -> tuple[str, int]:
    """Read reference-page text and recover strong hard-hyphen candidates."""

    reference_index = next(
        (
            index
            for index, row in enumerate(layout_rows)
            if str(row.get("text", "")).strip().casefold() == "references"
        ),
        None,
    )
    if reference_index is None:
        return markdown, 0
    start_page = int(layout_rows[reference_index].get("physical_page", 1))
    end_page = start_page
    for row in layout_rows[reference_index + 1 :]:
        if str(row.get("docling_type", "")).lower() == "sectionheaderitem":
            end_page = int(row.get("physical_page", end_page))
            break
        end_page = max(end_page, int(row.get("physical_page", end_page)))

    candidates: list[tuple[str, str]] = []
    try:
        reader = PdfReader(str(pdf_path))
        for page_no in range(start_page, min(end_page, len(reader.pages)) + 1):
            page_text = reader.pages[page_no - 1].extract_text() or ""
            candidates.extend(
                re.findall(r"\b([A-Za-z]+)-\s*\n([A-Za-z]+)\b", page_text)
            )
    except Exception:
        return markdown, 0
    return restore_reference_hyphen_candidates(markdown, candidates)


def _normalize_reference_entry(value: str) -> tuple[str, int]:
    """Normalize unambiguous typography damage in one reference entry."""

    text = " ".join(value.split())
    fixes = 0

    def apply(pattern: str, replacement: str | Any, *, flags: int = 0) -> None:
        nonlocal text, fixes
        text, count = re.subn(pattern, replacement, text, flags=flags)
        fixes += count

    def compose_diacritic(match: re.Match[str]) -> str:
        base = "i" if match.group(2) == "ı" else match.group(2)
        return unicodedata.normalize("NFC", base + DIACRITIC_MARKS[match.group(1)])

    apply(r"([´¨`ˇ])\s*([A-Za-zı])", compose_diacritic)
    # Some PDF text layers separate a standalone non-ASCII capital from the
    # rest of the same name, for example "Ł ukasz".
    apply(r"(?<![A-Za-zÀ-ɏ])([À-ÖØ-ÞĀ-Ž])\s+(?=[a-z])", r"\1")
    apply(r"\s+([,.;:])", r"\1")
    apply(r"(?<=\d):\s+(?=\d)", ":")
    apply(r"(?<=\d)[–—−](?=\d)", "-")

    def restore_page_range(match: re.Match[str]) -> str:
        digits = match.group(1)
        if len(digits) % 2:
            return match.group(0)
        middle = len(digits) // 2
        first, last = digits[:middle], digits[middle:]
        if int(last) < int(first):
            return match.group(0)
        return f"pages {first}-{last}"

    apply(r"\bpages\s+(\d{6,10})\b", restore_page_range, flags=re.IGNORECASE)
    return text, fixes


def normalize_reference_section(markdown: str) -> tuple[str, int, int, int]:
    """Normalize and audit a Markdown references section as a numbered list."""

    heading = REFERENCE_HEADING.search(markdown)
    if not heading:
        return markdown, 0, 0, 0
    following_heading = re.search(r"(?m)^#{1,6}[ \t]+\S", markdown[heading.end() :])
    following_image = re.search(r"(?m)^!\[", markdown[heading.end() :])
    boundary_offsets = [
        match.start()
        for match in (following_heading, following_image)
        if match is not None
    ]
    body_end = heading.end() + min(boundary_offsets) if boundary_offsets else len(markdown)
    body = markdown[heading.end() : body_end]
    raw_lines = [line.strip() for line in body.splitlines() if line.strip()]

    # A PDF serializer can split one bibliography item into several blocks.
    # Repair only cases where neighboring citation numbers prove the intended
    # ownership, avoiding guesses based on document titles or author names.
    repaired_lines: list[str] = []
    index = 0
    while index < len(raw_lines):
        line = raw_lines[index]
        standalone = re.fullmatch(r"\[(\d+)\]", line)
        if standalone:
            number = int(standalone.group(1))
            fragments: list[str] = []
            cursor = index + 1
            while cursor < len(raw_lines) and not REFERENCE_ENTRY.match(raw_lines[cursor]):
                if re.fullmatch(r"\[\d+\]", raw_lines[cursor]):
                    break
                fragments.append(raw_lines[cursor])
                cursor += 1
            next_entry = REFERENCE_ENTRY.match(raw_lines[cursor]) if cursor < len(raw_lines) else None
            if fragments and (next_entry is None or int(next_entry.group(1)) == number + 1):
                repaired_lines.append(f"- [{number}] {' '.join(fragments)}")
                index = cursor
                continue

        previous_entry = REFERENCE_ENTRY.match(repaired_lines[-1]) if repaired_lines else None
        next_entry = REFERENCE_ENTRY.match(raw_lines[index + 1]) if index + 1 < len(raw_lines) else None
        if previous_entry and next_entry:
            previous_number = int(previous_entry.group(1))
            next_number = int(next_entry.group(1))
            fake_ordinal = re.match(r"^(\d+)\.\s+(.+)$", line)
            continuation = None
            if fake_ordinal and int(fake_ordinal.group(1)) == next_number:
                continuation = fake_ordinal.group(2)
            elif not REFERENCE_ENTRY.match(line) and next_number == previous_number + 1:
                continuation = line
            if continuation:
                if repaired_lines[-1].endswith("-") and continuation[:1].islower():
                    repaired_lines[-1] = f"{repaired_lines[-1][:-1]}{continuation}"
                else:
                    repaired_lines[-1] = f"{repaired_lines[-1]} {continuation}"
                index += 1
                continue

        repaired_lines.append(line)
        index += 1

    raw_lines = repaired_lines
    normalized_lines: list[str] = []
    numbers: list[int] = []
    fixes = 0
    issues = 0
    for line in raw_lines:
        entry = REFERENCE_ENTRY.match(line)
        if not entry:
            normalized_lines.append(line)
            issues += 1
            continue
        number = int(entry.group(1))
        clean_entry, entry_fixes = _normalize_reference_entry(entry.group(2))
        normalized_lines.append(f"- [{number}] {clean_entry}")
        numbers.append(number)
        fixes += entry_fixes

    if numbers != list(range(1, len(numbers) + 1)):
        issues += 1
    normalized_body = "\n\n" + "\n".join(normalized_lines) + "\n\n"
    if normalized_body != body:
        fixes += 1
    result = markdown[: heading.end()] + normalized_body + markdown[body_end:].lstrip("\n")

    # These patterns should not remain after normalization. Count them as QA
    # issues instead of silently guessing at ambiguous source wording.
    reference_text = "\n".join(normalized_lines)
    issues += len(re.findall(r"(?m)^\d+\.\s+", reference_text))
    issues += len(re.findall(r"\s+[,.;:]", reference_text))
    issues += len(re.findall(r"\bpages\s+\d{6,10}\b", reference_text, re.IGNORECASE))
    issues += len(re.findall(r"[´¨ˇ]\s*[A-Za-zı]", reference_text))
    return result, len(numbers), fixes, issues


def _latex_symbol(value: str) -> str:
    return GREEK_LATEX.get(value, value)


def _identifier_latex(value: str) -> str:
    tokens = value.split()
    if not tokens:
        return value
    base = _latex_symbol(tokens[0])
    if len(tokens) == 1:
        return base
    if len(tokens) == 2:
        second = _latex_symbol(tokens[1])
        if tokens[0] in GREEK_LATEX and tokens[1].isdigit():
            return f"{base}_{second}"
        return f"{base}_{{{second}}}"
    superscript = _latex_symbol(tokens[1])
    subscript = _latex_symbol(tokens[2])
    return f"{base}_{{{subscript}}}^{{{superscript}}}"


IDENTIFIER_PATTERN = r"[A-Za-zα-ωΑ-Ωϵℓ](?:\s+[A-Za-z0-9α-ωΑ-Ωϵℓ]){0,2}"


def _latexize_expression(value: str) -> str:
    expression = value.strip().replace("−", "-").replace("...", r"\ldots")
    indexed_offset = re.compile(
        r"\b([A-Za-z])\s+([a-z0-9])\s*([+\-])\s*([A-Za-z0-9]+)"
        r"(?:\s*([+\-])\s*([A-Za-z0-9]+))?\b"
    )

    def replace_indexed_offset(match: re.Match[str]) -> str:
        index = f"{match.group(2)}{match.group(3)}{match.group(4)}"
        if match.group(5):
            index += f"{match.group(5)}{match.group(6)}"
        return f"{match.group(1)}_{{{index}}}"

    expression = indexed_offset.sub(replace_indexed_offset, expression)
    triple = re.compile(
        r"\b([A-Za-z])\s+([A-Za-z0-9α-ωΑ-Ωϵℓ])\s+([a-z0-9])\b"
    )
    expression = triple.sub(lambda match: _identifier_latex(match.group(0)), expression)
    pair = re.compile(r"\b([A-Za-zα-ωΑ-Ωϵℓ])\s+([a-z0-9])\b")
    expression = pair.sub(lambda match: _identifier_latex(match.group(0)), expression)
    greek = re.compile(r"(?<![\w\\])([α-ωΑ-Ωϵℓ])(?![\w])")
    expression = greek.sub(lambda match: _latex_symbol(match.group(1)), expression)
    expression = re.sub(
        r"(?<![A-Za-z])N\s*\(", lambda _: r"\mathcal{N}(", expression
    )
    expression = re.sub(r"\s*\|\s*", lambda _: r"\mid ", expression)
    expression = re.sub(r"\s*([=+\-*/(),\[\]])\s*", r"\1", expression)
    expression = re.sub(r"\s+", " ", expression).strip()
    return expression


def _protect_math(text: str) -> tuple[str, list[str]]:
    protected: list[str] = []

    def keep(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"@@MATH{len(protected) - 1}@@"

    pattern = re.compile(r"\$\$.*?\$\$|(?<!\\)\$(?!\$).*?(?<!\\)\$", re.DOTALL)
    return pattern.sub(keep, text), protected


def _restore_math(text: str, protected: list[str]) -> str:
    for index, value in enumerate(protected):
        text = text.replace(f"@@MATH{index}@@", value)
    return text


def _merge_adjacent_math_spans(text: str) -> str:
    pattern = re.compile(
        r"\$([^$\n]+)\$([0-9\s=+\-*/(),.∼≤≥]+)\$([^$\n]+)\$"
    )
    operator_map = {"∼": r"\sim", "≤": r"\le", "≥": r"\ge"}
    while True:
        match = pattern.search(text)
        if not match:
            break
        gap = match.group(2)
        for source, target in operator_map.items():
            gap = gap.replace(source, target)
        gap = re.sub(r"\s*([=+\-*/(),])\s*", r"\1", gap)
        gap = re.sub(r"\s+", " ", gap)
        replacement = f"${match.group(1)}{gap}{match.group(3)}$"
        text = text[: match.start()] + replacement + text[match.end() :]
    return text


def _normalize_math_paragraph(paragraph: str) -> tuple[str, int]:
    text, protected = _protect_math(paragraph)
    math_signal = bool(
        re.search(r"[=∈∼≤≥±×|\[\]]|[α-ωΑ-Ωϵ]", text)
        or re.search(r"\b[A-Za-z]\s+[a-z0-9]\b", text)
    )
    if not math_signal:
        return paragraph, 0

    created: list[str] = []

    def math_span(latex: str) -> str:
        created.append(f"${latex}$")
        return f"@@NEW{len(created) - 1}@@"

    vector_equality = re.compile(
        rf"\b({IDENTIFIER_PATTERN})\s*=\s*(\[[^\]]{{1,180}}\])"
    )
    text = vector_equality.sub(
        lambda match: math_span(
            f"{_identifier_latex(match.group(1))}={_latexize_expression(match.group(2))}"
        ),
        text,
    )

    # Function calls with mathematical arguments, including indexed function
    # names such as v theta (...). Natural-language parentheticals do not match
    # because the function name must be one mathematical token.
    generic_function = re.compile(
        rf"\b({IDENTIFIER_PATTERN})\s*\(\s*"
        rf"((?:[^()]|\([^()]*\)){{1,180}})\s*\)"
    )

    def replace_generic_function(match: re.Match[str]) -> str:
        arguments = match.group(2)
        if not re.search(r"[|,=∈∼α-ωΑ-Ωϵℓ]|\b[A-Za-z]\s+[a-z0-9]\b", arguments):
            return match.group(0)
        name = _identifier_latex(match.group(1))
        if name == "N":
            name = r"\mathcal{N}"
        return math_span(f"{name}({_latexize_expression(arguments)})")

    text = generic_function.sub(replace_generic_function, text)

    # Functions with two indexed arguments, e.g. p ( A t | o t ).
    func_pattern = re.compile(
        r"\b([A-Za-z])\s*\(\s*"
        r"([A-Za-zα-ωΑ-Ωϵℓ](?:\s+[A-Za-z0-9α-ωΑ-Ωϵℓ]){1,2})\s*"
        r"([|,])\s*"
        r"([A-Za-zα-ωΑ-Ωϵℓ](?:\s+[A-Za-z0-9α-ωΑ-Ωϵℓ]){1,2})\s*\)"
    )

    def replace_function(match: re.Match[str]) -> str:
        separator = r"\mid " if match.group(3) == "|" else ","
        return math_span(
            f"{match.group(1)}({_identifier_latex(match.group(2))}"
            f"{separator}{_identifier_latex(match.group(4))})"
        )

    text = func_pattern.sub(replace_function, text)

    relation_pattern = re.compile(
        r"\b([A-Za-zα-ωΑ-Ωϵℓ])\s*(=|∈|∼|≤|≥)\s*"
        r"(\[\s*[-+0-9.,\s]+\]|[-+]?\d+(?:\s*\.\s*\d+)?)"
    )

    def replace_relation(match: re.Match[str]) -> str:
        operator = {"∈": r"\in", "∼": r"\sim", "≤": r"\le", "≥": r"\ge"}.get(
            match.group(2), match.group(2)
        )
        right = re.sub(r"\s*([,.\[\]])\s*", r"\1", match.group(3))
        return math_span(f"{_latex_symbol(match.group(1))}{operator}{right}")

    text = relation_pattern.sub(replace_relation, text)

    triple_pattern = re.compile(
        r"\b([A-Za-z])\s+([A-Za-z0-9α-ωΑ-Ωϵℓ])\s+([a-z0-9])\b"
    )
    text = triple_pattern.sub(lambda match: math_span(_identifier_latex(match.group(0))), text)

    pair_pattern = re.compile(r"\b([A-Za-zα-ωΑ-Ωϵℓ])\s+([a-z0-9])\b")
    text = pair_pattern.sub(lambda match: math_span(_identifier_latex(match.group(0))), text)

    # Greek symbols that remain standalone are mathematical atoms in a
    # math-rich paragraph. Ordinary one-letter English words are left alone.
    greek_pattern = re.compile(r"(?<![\w\\])([α-ωΑ-Ωϵℓ])(?![\w])")
    text = greek_pattern.sub(lambda match: math_span(_latex_symbol(match.group(1))), text)

    for index, value in enumerate(created):
        text = text.replace(f"@@NEW{index}@@", value)
    text = _restore_math(text, protected)
    text = _merge_adjacent_math_spans(text)
    text = re.sub(
        r"\$([A-Za-z]+)_\{([A-Za-z0-9]+)\}\$\s*[′']",
        lambda match: f"${match.group(1)}_{{{match.group(2)}'}}$",
        text,
    )
    text = re.sub(
        r"(?<![\w$])([ijkn])\s+th\b",
        lambda match: f"${match.group(1)}$-th",
        text,
    )
    text = re.sub(r"\$\s+([,.;:])", r"$\1", text)
    text = re.sub(r"\$\s+([)\]])", r"$\1", text)
    return text, len(created)


def normalize_inline_math(markdown: str) -> tuple[str, int]:
    pieces = re.split(r"(```.*?```)", markdown, flags=re.DOTALL)
    total = 0
    for piece_index in range(0, len(pieces), 2):
        blocks = pieces[piece_index].split("\n\n")
        for block_index, block in enumerate(blocks):
            if not block.strip() or block.lstrip().startswith(("![", "<!--")):
                continue
            blocks[block_index], created = _normalize_math_paragraph(block)
            total += created
        pieces[piece_index] = "\n\n".join(blocks)
    return "".join(pieces), total


def make_contact_sheet(image_paths: list[Path], output_path: Path) -> None:
    if not image_paths:
        return
    cards: list[Image.Image] = []
    for index, path in enumerate(image_paths, start=1):
        image = Image.open(path).convert("RGB")
        image.thumbnail((760, 360), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (800, image.height + 70), "white")
        card.paste(image, ((800 - image.width) // 2, 45))
        ImageDraw.Draw(card).text((18, 15), f"Figure crop {index}: {path.name}", fill="black")
        cards.append(ImageOps.expand(card, border=1, fill="#b9b9b9"))
    sheet = Image.new(
        "RGB",
        (max(card.width for card in cards), sum(card.height for card in cards) + 20 * (len(cards) - 1)),
        "#eceff2",
    )
    y = 0
    for card in cards:
        sheet.paste(card, (0, y))
        y += card.height + 20
    sheet.save(output_path, optimize=True)


def write_qa_report(
    output_path: Path,
    markdown: str,
    stats: BuildStats,
    source_pdf: Path,
) -> str:
    review_reasons: list[str] = []
    if IMAGE_PLACEHOLDER in markdown or stats.picture_placeholder_mismatch:
        review_reasons.append("picture placeholder mismatch")
    if UNRESOLVED_FORMULA_PREFIX in markdown or stats.formulas_unresolved:
        review_reasons.append("formula OCR incomplete")
    if stats.formula_placeholder_mismatch:
        review_reasons.append("formula metadata/placeholder mismatch")
    if stats.formulas_suspicious:
        review_reasons.append("formula OCR contains suspicious prose-like tokens")
    if stats.pages_missing:
        review_reasons.append(
            "missing physical pages: " + ", ".join(str(page) for page in stats.pages_missing)
        )
    if stats.reference_issues:
        review_reasons.append("references contain unresolved numbering or typography issues")
    status = "REVIEW" if review_reasons else "PASS"
    lines = [
        "# Paper conversion QA",
        "",
        f"- status: **{status}**",
        f"- source PDF: `{source_pdf.name}`",
        f"- Markdown characters: {len(markdown):,}",
        f"- physical pages: {stats.pages_observed}/{stats.pages_expected}",
        f"- missing pages: {stats.pages_missing or 'none'}",
        f"- pictures: {stats.pictures_embedded}/{stats.pictures_detected}",
        f"- formulas decoded: {stats.formulas_decoded}/{stats.formulas_detected}",
        f"- formulas sanitized: {stats.formulas_sanitized}",
        f"- suspicious formulas: {stats.formulas_suspicious}",
        f"- structural blocks normalized: {stats.structure_fixes}",
        f"- split list continuations repaired: {stats.list_continuations_repaired}",
        f"- references detected: {stats.references_detected}",
        f"- reference typography fixes: {stats.reference_fixes}",
        f"- reference hyphens restored: {stats.reference_hyphens_restored}",
        f"- unresolved reference issues: {stats.reference_issues}",
        f"- epigraphs formatted: {stats.epigraphs_formatted}",
        f"- inline math spans normalized: {stats.inline_math_spans}",
        "",
        "## Review reasons",
        "",
    ]
    lines.extend(f"- {reason}" for reason in review_reasons or ["none"])
    lines.extend(
        [
            "",
            "## Processing guarantees",
            "",
            "- Reading order comes from Docling's document tree; coordinate sorting is not used.",
            "- Figures are cropped automatically from detected picture blocks.",
            "- Display formulas come only from the configured formula OCR backend.",
            "- No document title, model name, equation, or wording is hard-coded.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status


def write_effect_overview(
    output_path: Path,
    source_pdf: Path,
    relative_images: list[Path],
    stats: BuildStats,
    qa_status: str,
) -> None:
    lines = [
        "# Paper conversion overview",
        "",
        f"- source: `{source_pdf.name}`",
        f"- QA: **{qa_status}**",
        f"- pictures: {stats.pictures_embedded}/{stats.pictures_detected}",
        f"- formulas: {stats.formulas_decoded}/{stats.formulas_detected}",
        f"- structural fixes: {stats.structure_fixes}",
        f"- epigraphs: {stats.epigraphs_formatted}",
        f"- inline math spans: {stats.inline_math_spans}",
        "",
        "The output was generated by the generic paper pipeline without document-specific rules.",
    ]
    if relative_images:
        lines.extend(["", "## Figure samples", ""])
        for index, path in enumerate(relative_images[:3], start=1):
            lines.extend([f"![Figure sample {index}]({path.as_posix()})", ""])
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def build_readable_document(
    *,
    pdf_path: Path,
    base_markdown: str,
    layout_rows: list[dict[str, Any]],
    output_dir: Path,
    scale: float = 2.5,
    page_range: tuple[int, int] | None = None,
) -> BuildStats:
    output_dir.mkdir(parents=True, exist_ok=True)
    pictures = rows_of_type(layout_rows, "picture")
    formulas = formula_rows_with_pdf_text(
        pdf_path,
        rows_of_type(layout_rows, "formula"),
    )
    stats = BuildStats(pictures_detected=len(pictures), formulas_detected=len(formulas))
    total_pages = len(PdfReader(str(pdf_path)).pages)
    (
        stats.pages_expected,
        stats.pages_observed,
        stats.pages_missing,
    ) = audit_page_coverage(layout_rows, total_pages, page_range)

    image_paths = crop_pictures(pdf_path, pictures, output_dir / "assets", scale)
    relative_images = [Path("assets") / path.name for path in image_paths]
    markdown = replace_picture_placeholders(base_markdown, relative_images, stats)
    markdown = replace_formula_placeholders(markdown, formulas, stats)
    markdown, stats.list_continuations_repaired = repair_split_list_continuations(
        markdown,
        layout_rows,
    )
    (
        markdown,
        stats.references_detected,
        stats.reference_fixes,
        stats.reference_issues,
    ) = normalize_reference_section(markdown)
    markdown, stats.reference_hyphens_restored = restore_reference_hyphens_from_pdf(
        markdown,
        pdf_path,
        layout_rows,
    )
    stats.reference_fixes += stats.reference_hyphens_restored
    markdown, stats.structure_fixes = normalize_paper_structure(markdown)
    markdown, stats.epigraphs_formatted = format_epigraphs(markdown)
    markdown, stats.inline_math_spans = normalize_inline_math(markdown)
    (output_dir / "document.md").write_text(markdown, encoding="utf-8")

    make_contact_sheet(image_paths, output_dir / "figure_contact_sheet.png")
    qa_status = write_qa_report(output_dir / "qa_report.md", markdown, stats, pdf_path)
    write_json(output_dir / "qa_report.json", {"status": qa_status, **asdict(stats)})
    write_effect_overview(output_dir / "效果总览.md", pdf_path, relative_images, stats, qa_status)
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--base-md", type=Path, required=True)
    parser.add_argument("--layout-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=2.5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stats = build_readable_document(
        pdf_path=args.pdf,
        base_markdown=args.base_md.read_text(encoding="utf-8"),
        layout_rows=read_jsonl(args.layout_jsonl),
        output_dir=args.output_dir,
        scale=args.scale,
    )
    print(f"output={args.output_dir}")
    print(json.dumps(asdict(stats), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
