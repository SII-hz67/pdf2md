from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import enrich_equation_latex
import generate_mechanics_readable_md as readable_md


class FormulaOutputTests(unittest.TestCase):
    def test_equation_assets_are_not_copied_in_latex_only_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            source.mkdir()
            (source / "eq.png").write_bytes(b"png")

            rows = [{"equation_id": "eq-1", "asset_path": "eq.png", "latex": "F=ma"}]
            copied = readable_md.copy_asset_rows(
                rows,
                root / "result",
                source / "equations.jsonl",
                "equations",
                "equation_id",
                copy_assets=False,
            )

            self.assertNotIn("asset_path", copied[0])
            self.assertFalse((root / "result" / "equations").exists())

    def test_layout_formula_renders_latex_without_image(self) -> None:
        blocks = [{"block_type": "formula", "equation_id": "eq-1", "asset_path": "old.png"}]
        equations = [{"equation_id": "eq-1", "latex": "F=ma", "latex_review_required": False}]

        rebound = readable_md.rebind_layout_assets(blocks, [], equations)
        rendered = "\n".join(readable_md.render_layout_block(rebound[0]))

        self.assertIn("F=ma", rendered)
        self.assertNotIn("![", rendered)
        self.assertNotIn("asset_path", rebound[0])

    def test_omitted_false_positive_formula_renders_nothing(self) -> None:
        block = {
            "block_type": "formula",
            "equation_id": "eq-false-positive",
            "omit_from_output": True,
            "asset_path": "old.png",
        }
        self.assertEqual(readable_md.render_layout_block(block), [])

    def test_manual_omit_row_is_loaded_without_latex(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "manual.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "equation_id": "eq-duplicate",
                        "latex": "",
                        "omit_from_output": True,
                        "omit_reason": "duplicate",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            rows = enrich_equation_latex.load_manual_latex(path)
            self.assertTrue(rows["eq-duplicate"]["omit_from_output"])

    def test_prose_uses_inline_latex_for_symbols_relations_and_units(self) -> None:
        text = "杆AB在A点受力F作用，且F=20kN，α=30°，比例尺μ=1kN/mm，沿x轴。"
        rendered = readable_md.format_inline_math(text)

        self.assertIn("$AB$", rendered)
        self.assertIn("$A$", rendered)
        self.assertIn("$F$", rendered)
        self.assertIn(r"$F = 20\,\mathrm{kN}$", rendered)
        self.assertIn(r"$\alpha = 30^\circ$", rendered)
        self.assertIn(r"$\mu = 1\,\mathrm{kN/mm}$", rendered)
        self.assertIn("$x$", rendered)

    def test_prose_with_greek_symbols_is_not_misclassified_as_display_formula(self) -> None:
        text = "设α和β表示力F与x轴和y轴正向间的夹角。"
        self.assertFalse(readable_md.is_formula_like_line(text))
        rendered = readable_md.format_formula_blocks(text)
        self.assertNotIn("```text", rendered)
        self.assertIn(r"$\alpha$", rendered)
        self.assertIn(r"$\beta$", rendered)

    def test_text_formula_override_uses_correct_source_subscript(self) -> None:
        block = {
            "block_type": "text",
            "physical_page": 47,
            "self_ref": "#/texts/194",
            "text": "OCR error",
        }
        rendered = readable_md.render_layout_block(block)
        self.assertEqual(rendered, ["$$", r"\sum F_z = 0", "$$", ""])

    def test_reviewed_prose_override_formats_indexed_forces_and_units(self) -> None:
        block = {
            "block_type": "text",
            "physical_page": 48,
            "self_ref": "#/texts/218",
            "text": "bad OCR",
        }
        rendered = "\n".join(readable_md.render_layout_block(block))
        self.assertIn(r"$F_{1} = 100\,\mathrm{N}$", rendered)
        self.assertIn(r"$F_{2} = 50\,\mathrm{N}$", rendered)
        self.assertIn(r"$F_{3} = 50\,\mathrm{N}$", rendered)
        self.assertIn("$AB$", rendered)


if __name__ == "__main__":
    unittest.main()
