import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import build_paper_readable_md as paper_md
import paper2md


class PaperReadableMarkdownTests(unittest.TestCase):
    def test_replace_picture_placeholders_preserves_order(self) -> None:
        markdown = "A\n\n<!-- image -->\n\nB\n\n<!-- image -->"
        stats = paper_md.BuildStats(pictures_detected=2)
        result = paper_md.replace_picture_placeholders(
            markdown,
            [Path("assets/first.png"), Path("assets/second.png")],
            stats,
        )
        self.assertLess(result.index("first.png"), result.index("second.png"))
        self.assertNotIn("<!-- image -->", result)
        self.assertEqual(stats.pictures_embedded, 2)
        self.assertEqual(stats.picture_placeholder_mismatch, 0)

    def test_picture_count_mismatch_is_reported_not_hidden(self) -> None:
        stats = paper_md.BuildStats(pictures_detected=0)
        result = paper_md.replace_picture_placeholders("<!-- image -->", [], stats)
        self.assertIn("<!-- image -->", result)
        self.assertEqual(stats.picture_placeholder_mismatch, 1)

    def test_formula_latex_comes_only_from_generic_metadata(self) -> None:
        stats = paper_md.BuildStats(formulas_detected=2)
        markdown = "<!-- formula-not-decoded -->\n\n<!-- formula-not-decoded -->"
        rows = [
            {"text": r"E=mc^2"},
            {"text": ""},
        ]
        result = paper_md.replace_formula_placeholders(markdown, rows, stats)
        self.assertIn("$$\nE=mc^2\n$$", result)
        self.assertIn("formula-unresolved: formula_002", result)
        self.assertEqual(stats.formulas_decoded, 1)
        self.assertEqual(stats.formulas_unresolved, 1)

    def test_decoded_serializer_formula_does_not_create_placeholder_mismatch(self) -> None:
        stats = paper_md.BuildStats(formulas_detected=1)
        result = paper_md.replace_formula_placeholders(
            "Text before.\n\n$$E=mc^2$$",
            [{"text": "E=mc^2"}],
            stats,
        )
        self.assertEqual(result, "Text before.\n\n$$E=mc^2$$")
        self.assertEqual(stats.formula_placeholder_mismatch, 0)
        self.assertEqual(stats.formulas_decoded, 1)

    def test_prose_like_formula_ocr_is_flagged(self) -> None:
        self.assertTrue(
            paper_md.formula_is_suspicious(
                r"E=mc^2,\quad \stackrel{\text{noise}}{\ t a s k s}"
            )
        )

    def test_trailing_prose_formula_noise_is_removed_generically(self) -> None:
        raw = r"E=mc^2,\quad \stackrel{\text{noise}}{\ w o r d s}"
        clean, changed = paper_md.sanitize_formula_latex(raw)
        self.assertTrue(changed)
        self.assertEqual(clean, "E=mc^2,")
        self.assertFalse(paper_md.formula_is_suspicious(clean))

        markdown = f"Before\n\n$${raw}$$\n\nAfter"
        stats = paper_md.BuildStats(formulas_detected=1)
        result = paper_md.replace_formula_placeholders(
            markdown,
            [{"text": raw}],
            stats,
        )
        self.assertIn("$$E=mc^2,$$", result)
        self.assertNotIn("w o r d s", result)
        self.assertEqual(stats.formulas_sanitized, 1)
        self.assertEqual(stats.formulas_suspicious, 0)

    def test_legitimate_stackrel_is_preserved(self) -> None:
        raw = r"x\stackrel{\mathrm{def}}{=}y"
        clean, changed = paper_md.sanitize_formula_latex(raw)
        self.assertFalse(changed)
        self.assertEqual(clean, raw)

    def test_pdf_text_repairs_formula_words_and_numbered_tail_noise(self) -> None:
        raw = (
            r"M i c r \ R e c a l l = \frac { \text {True Positives} }"
            r" { \text {True Positives} + \text {False Negatives} }"
            r" \quad ( 4 ) \quad \begin{matrix} \text {noise} \end{matrix}"
        )
        pdf_text = (
            "Micro Recall =\r\nTrue Positives\r\n"
            "True Positives + False Negatives\r\n(4)"
        )
        clean, changed = paper_md.sanitize_formula_latex(raw, pdf_text)
        self.assertTrue(changed)
        self.assertIn(r"\mathrm{Micro}", clean)
        self.assertIn(r"\mathrm{Recall}", clean)
        self.assertTrue(clean.endswith(r"\qquad (4)"))
        self.assertNotIn("matrix", clean)
        self.assertFalse(paper_md.formula_is_suspicious(clean))

    def test_pdf_text_corrects_near_match_inside_formula_text(self) -> None:
        raw = r"\max \, \text {relative Frier MAE} = x \quad ( 2 )"
        clean, changed = paper_md.sanitize_formula_latex(
            raw,
            "Max relative Brier MAE =\r\nx\r\n(2)",
        )
        self.assertTrue(changed)
        self.assertIn(r"\text {relative Brier MAE}", clean)

    def test_alignment_debris_is_removed_and_missing_tag_is_restored(self) -> None:
        raw = (
            r"\emph { a r } \quad & \mathcal { L } = x"
            r" \\ & . \\"
        )
        clean, changed = paper_md.sanitize_formula_latex(raw, "L = x\r\n(1)")
        self.assertTrue(changed)
        self.assertEqual(clean, r"\mathcal { L } = x \qquad (1)")
        self.assertFalse(paper_md.formula_is_suspicious(clean))

    def test_multiletter_subscript_uses_pdf_word_evidence(self) -> None:
        raw = r"q _ { r o b o t , i } = q _ { i } \ ( 6 ) \quad ^x_y"
        clean, _changed = paper_md.sanitize_formula_latex(
            raw,
            "qrobot,i = qi (6)",
        )
        self.assertIn(r"\mathrm{robot}", clean)
        self.assertNotIn("^x_y", clean)
        self.assertFalse(paper_md.formula_is_suspicious(clean))

    def test_pdf_text_does_not_absorb_subscript_into_text_label(self) -> None:
        raw = r"\text {Precision} _ { k } + \text {Recall} _ { k } \quad ( 10 )"
        clean, _changed = paper_md.sanitize_formula_latex(
            raw,
            "Precisionk + Recallk (10)",
        )
        self.assertIn(r"\text {Precision} _ { k }", clean)
        self.assertIn(r"\text {Recall} _ { k }", clean)
        self.assertNotIn("Precisionk", clean)

    def test_pdf_text_removes_unverified_prose_from_formula(self) -> None:
        raw = (
            r"0 . 7 5 \ \text { we } \ \nabla _ { a } x + \\"
            r" \text {ad of the } \quad \beta (x-y^{\text {cond}}), \\"
            r" \text {mitigate}"
        )
        pdf_text = "∇a x + β(x-y uncond),"
        clean, changed = paper_md.sanitize_formula_latex(raw, pdf_text)
        self.assertTrue(changed)
        self.assertTrue(clean.startswith(r"\nabla"))
        self.assertIn(r"\text {uncond}", clean)
        self.assertNotIn("0 . 75", clean)
        self.assertNotIn("we", clean)
        self.assertNotIn("ad of the", clean)
        self.assertNotIn("mitigate", clean)
        self.assertFalse(paper_md.formula_is_suspicious(clean, pdf_text))

    def test_short_uppercase_formula_abbreviation_is_preserved(self) -> None:
        raw = r"\mathcal { L } _ { \text {CF} } (x)"
        clean, _changed = paper_md.sanitize_formula_latex(raw, "L(x)")
        self.assertIn(r"\text {CF}", clean)
        self.assertFalse(paper_md.formula_is_suspicious(clean, "L(x)"))

    def test_adjacent_formula_text_labels_keep_visible_spacing(self) -> None:
        raw = r"P e r c e n t a g e \text {invalids} = x"
        clean, _changed = paper_md.sanitize_formula_latex(
            raw,
            "Percentage invalids = x",
        )
        self.assertIn(r"\mathrm{Percentage}\ \text {invalids}", clean)

    def test_epigraph_and_attribution_are_grouped_generically(self) -> None:
        source = (
            "## I. INTRODUCTION\n\n"
            "A sufficiently long quotation belongs to an epigraph and ends with punctuation.\n\n"
            "Ada A. Author, A General Book Title\n\n"
            "The article starts here."
        )
        result, count = paper_md.format_epigraphs(source)
        self.assertEqual(count, 1)
        self.assertIn(
            "> — Ada A. Author, *A General Book Title*",
            result,
        )
        self.assertIn(
            "> A sufficiently long quotation belongs to an epigraph",
            result,
        )

    def test_front_matter_page_number_and_abstract_are_normalized(self) -> None:
        source = "1\n\n## A Generic Paper\n\nAbstract -The abstract body starts here."
        result, count = paper_md.normalize_paper_structure(source)
        self.assertEqual(count, 2)
        self.assertTrue(result.startswith("## A Generic Paper"))
        self.assertIn("## Abstract\n\nThe abstract body starts here.", result)

    def test_cross_page_list_continuation_drops_serializer_ordinal(self) -> None:
        source = (
            "- [11] Generic Authors. Palm-\n"
            "9. e: An embodied multimodal language model.\n"
            "- [12] Another reference."
        )
        layout_rows = [
            {
                "docling_type": "ListItem",
                "sequence_no": 1,
                "physical_page": 12,
                "text": "Generic Authors. Palm-",
                "bbox": {"l": 312, "t": 99, "r": 563, "b": 66},
                "page_size": {"width": 612, "height": 792},
            },
            {
                "docling_type": "ListItem",
                "sequence_no": 2,
                "physical_page": 13,
                "text": "e: An embodied multimodal language model.",
                "bbox": {"l": 71, "t": 733, "r": 300, "b": 712},
                "page_size": {"width": 612, "height": 792},
            },
        ]
        result, count = paper_md.repair_split_list_continuations(
            source,
            layout_rows,
        )
        self.assertEqual(count, 1)
        self.assertIn("Palm-e: An embodied multimodal language model.", result)
        self.assertNotIn("9. e:", result)

    def test_regular_ordered_list_is_not_treated_as_page_continuation(self) -> None:
        source = "A heading-\n9. expected ordered item"
        result, count = paper_md.repair_split_list_continuations(source, [])
        self.assertEqual(count, 0)
        self.assertEqual(result, source)

    def test_same_page_column_continuation_is_rejoined(self) -> None:
        source = "- [22] A reference ending in vision-\n21. based manipulation."
        layout_rows = [
            {
                "docling_type": "ListItem",
                "sequence_no": 1,
                "physical_page": 13,
                "text": "A reference ending in vision-",
                "bbox": {"l": 49, "t": 111, "r": 300, "b": 66},
                "page_size": {"width": 612, "height": 792},
            },
            {
                "docling_type": "ListItem",
                "sequence_no": 2,
                "physical_page": 13,
                "text": "based manipulation.",
                "bbox": {"l": 334, "t": 733, "r": 563, "b": 712},
                "page_size": {"width": 612, "height": 792},
            },
        ]
        result, count = paper_md.repair_split_list_continuations(source, layout_rows)
        self.assertEqual(count, 1)
        self.assertEqual(result, "- [22] A reference ending in vision-based manipulation.")

    def test_serializer_bullet_on_continuation_is_removed(self) -> None:
        source = "- [22] A reference ending in vision-\n- based manipulation."
        layout_rows = [
            {
                "docling_type": "ListItem",
                "sequence_no": 1,
                "physical_page": 13,
                "text": "A reference ending in vision-",
                "bbox": {"l": 49, "t": 111, "r": 300, "b": 66},
                "page_size": {"width": 612, "height": 792},
            },
            {
                "docling_type": "ListItem",
                "sequence_no": 2,
                "physical_page": 13,
                "text": "based manipulation.",
                "bbox": {"l": 334, "t": 733, "r": 563, "b": 712},
                "page_size": {"width": 612, "height": 792},
            },
        ]
        result, count = paper_md.repair_split_list_continuations(source, layout_rows)
        self.assertEqual(count, 1)
        self.assertEqual(result, "- [22] A reference ending in vision-based manipulation.")

    def test_plain_text_venue_continuation_joins_with_space(self) -> None:
        source = "- [3] A paper title.\n\nProceedings, 2024."
        layout_rows = [
            {
                "docling_type": "ListItem",
                "sequence_no": 1,
                "physical_page": 12,
                "text": "A paper title.",
                "bbox": {"l": 49, "t": 111, "r": 300, "b": 66},
                "page_size": {"width": 612, "height": 792},
            },
            {
                "docling_type": "TextItem",
                "sequence_no": 2,
                "physical_page": 12,
                "text": "Proceedings, 2024.",
                "bbox": {"l": 334, "t": 733, "r": 563, "b": 712},
                "page_size": {"width": 612, "height": 792},
            },
        ]
        result, count = paper_md.repair_split_list_continuations(source, layout_rows)
        self.assertEqual(count, 1)
        self.assertEqual(result, "- [3] A paper title. Proceedings, 2024.")

    def test_reference_section_normalizes_typography_and_page_ranges(self) -> None:
        source = (
            "## REFERENCES\n\n"
            "- [1] Andr´ e and Bj¨ orn. A title. Journal , pages 879893.\n\n"
            "- [2] Ł ukasz. Another title. Volume 35: 10-12.\n\n"
            "## APPENDIX\n"
        )
        result, detected, fixes, issues = paper_md.normalize_reference_section(source)
        self.assertEqual(detected, 2)
        self.assertGreaterEqual(fixes, 6)
        self.assertEqual(issues, 0)
        self.assertIn("André and Björn", result)
        self.assertIn("Journal, pages 879-893", result)
        self.assertIn("Łukasz", result)
        self.assertIn("35:10-12", result)
        self.assertNotIn("\n\n- [2]", result)

    def test_reference_audit_flags_non_entry_text_and_bad_numbering(self) -> None:
        source = (
            "## References\n\n"
            "- [1] First.\n"
            "unjoined continuation\n"
            "- [3] Third.\n"
        )
        _result, detected, _fixes, issues = paper_md.normalize_reference_section(source)
        self.assertEqual(detected, 2)
        self.assertGreaterEqual(issues, 2)

    def test_reference_continuations_use_neighboring_number_evidence(self) -> None:
        source = (
            "## References\n\n"
            "- [1] First entry ending with an author named Tan-\n"
            "2. ner, and the rest of the first entry.\n"
            "- [2] Second entry ending with and\n"
            "a plain continuation of the second entry.\n"
            "- [3] Third entry.\n"
        )
        result, detected, _fixes, issues = paper_md.normalize_reference_section(source)
        self.assertEqual(detected, 3)
        self.assertEqual(issues, 0)
        self.assertIn("Tanner, and the rest of the first entry.", result)
        self.assertIn("Second entry ending with and a plain continuation", result)

    def test_standalone_reference_marker_and_fragments_are_merged(self) -> None:
        source = (
            "## References\n\n"
            "- [1] First.\n"
            "[2]\n"
            "A. Author and B. Author,\n"
            "'A title,' in Venue,\n"
            "2025.\n"
            "- [3] Third.\n"
        )
        result, detected, _fixes, issues = paper_md.normalize_reference_section(source)
        self.assertEqual(detected, 3)
        self.assertEqual(issues, 0)
        self.assertIn("- [2] A. Author and B. Author, 'A title,' in Venue, 2025.", result)

    def test_reference_section_stops_before_author_biography_images(self) -> None:
        source = (
            "## References\n\n"
            "- [1] A reference.\n"
            "![Author portrait](assets/author.png)\n"
            "Author biography.\n"
        )
        result, detected, _fixes, issues = paper_md.normalize_reference_section(source)
        self.assertEqual(detected, 1)
        self.assertEqual(issues, 0)
        self.assertIn("![Author portrait]", result)
        self.assertIn("Author biography.", result)

    def test_reference_hyphens_use_strong_pdf_linebreak_evidence(self) -> None:
        source = (
            "## References\n\n"
            "- [1] crossdomain and selfsupervision.\n"
            "- [2] JeanBaptiste wrote about vision-languageaction.\n"
            "- [3] Ordinary diffusion remains unchanged.\n"
            "- [4] A language model uses open-knowledge data.\n"
            "- [5] Okrobot is a title token.\n"
        )
        candidates = [
            ("cross", "domain"),
            ("self", "supervision"),
            ("Jean", "Baptiste"),
            ("language", "action"),
            ("diffu", "sion"),
            ("lan", "guage"),
            ("knowl", "edge"),
            ("Ok", "robot"),
        ]
        result, count = paper_md.restore_reference_hyphen_candidates(source, candidates)
        self.assertEqual(count, 5)
        self.assertIn("cross-domain", result)
        self.assertIn("self-supervision", result)
        self.assertIn("Jean-Baptiste", result)
        self.assertIn("vision-language-action", result)
        self.assertIn("Ordinary diffusion", result)
        self.assertIn("A language model uses open-knowledge data", result)
        self.assertIn("Ok-robot is a title token", result)

    def test_inline_math_is_normalized_without_document_profile(self) -> None:
        source = (
            "We model p ( A t | o t ) with H = 50, use τ ∈ [0 , 1], "
            "and integrate with δ = 0 . 1."
        )
        result, count = paper_md.normalize_inline_math(source)
        self.assertGreaterEqual(count, 4)
        self.assertIn(r"$p(A_{t}\mid o_{t})$", result)
        self.assertIn(r"$H=50$", result)
        self.assertIn(r"$\tau\in[0,1]$", result)
        self.assertIn(r"$\delta=0.1$", result)

    def test_vector_indices_keep_offsets_inside_subscript(self) -> None:
        source = "The chunk is A t = [ a t , a t +1 , ..., a t + H -1 ] ."
        result, _count = paper_md.normalize_inline_math(source)
        self.assertIn(
            r"$A_{t}=[a_{t},a_{t+1},\ldots,a_{t+H-1}]$",
            result,
        )

    def test_nested_distribution_expression_stays_balanced(self) -> None:
        source = "The path is q ( A τ t | A t ) = N ( τ A t , (1 -τ ) I ) ."
        result, _count = paper_md.normalize_inline_math(source)
        self.assertIn(
            r"$q(A_{t}^{\tau}\mid A_{t})=\mathcal{N}(\tau A_{t},(1-\tau)I)$",
            result,
        )
        self.assertNotIn(r"\tau$ )", result)

    def test_required_formula_mode_fails_when_model_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(RuntimeError, "CodeFormulaV2"):
                paper2md.resolve_formula_mode("required", Path(temp_dir))

    def test_auto_formula_mode_records_explicit_warning(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            enabled, warnings = paper2md.resolve_formula_mode("auto", Path(temp_dir))
        self.assertFalse(enabled)
        self.assertTrue(any("unavailable" in warning for warning in warnings))

    def test_auto_ocr_skips_text_pdf_and_keeps_scan_ocr(self) -> None:
        source = Path("paper.pdf")
        with patch.object(paper2md, "source_has_usable_text", return_value=True):
            enabled, reason = paper2md.resolve_ocr_mode("auto", source, (1, 3))
        self.assertFalse(enabled)
        self.assertEqual(reason, "usable_text_layer")

        with patch.object(paper2md, "source_has_usable_text", return_value=False):
            enabled, reason = paper2md.resolve_ocr_mode("auto", source, (1, 3))
        self.assertTrue(enabled)
        self.assertEqual(reason, "scan_or_weak_text")

    def test_full_document_conversion_omits_null_page_range(self) -> None:
        converter = Mock()
        source = Path("paper.pdf")
        paper2md.convert_document(converter, source, None)
        converter.convert.assert_called_once_with(source)

    def test_partial_conversion_passes_explicit_page_range(self) -> None:
        converter = Mock()
        source = Path("paper.pdf")
        paper2md.convert_document(converter, source, (2, 5))
        converter.convert.assert_called_once_with(source, page_range=(2, 5))

    def test_page_batches_cover_full_document_without_overlap(self) -> None:
        self.assertEqual(
            paper2md.plan_page_batches(25, None, 12),
            [(1, 12), (13, 24), (25, 25)],
        )
        self.assertEqual(
            paper2md.plan_page_batches(25, (5, 17), 6),
            [(5, 10), (11, 16), (17, 17)],
        )

    def test_page_coverage_reports_missing_physical_pages(self) -> None:
        rows = [{"physical_page": 1}, {"physical_page": 2}, {"physical_page": 4}]
        expected, observed, missing = paper_md.audit_page_coverage(rows, 4)
        self.assertEqual((expected, observed, missing), (4, 3, [3]))


if __name__ == "__main__":
    unittest.main()
