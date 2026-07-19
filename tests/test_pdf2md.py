from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pdf2md
import pdf_to_agent
import qa_report
import visual_qa
import build_llm_corpus
import unlimited_ocr_backend


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class FakePage:
    def __init__(self, text: str) -> None:
        self.text = text

    def extract_text(self) -> str:
        return self.text


class FakeReader:
    def __init__(self, _path: str) -> None:
        self.pages = [FakePage("one"), FakePage("two"), FakePage("three")]


class FakeDoclingDocument:
    def __init__(self) -> None:
        self.pages = {11: object(), 12: object()}

    def export_to_markdown(self, *, page_no: int) -> str:
        return {11: "第十一页正文", 12: "第十二页正文"}[page_no]


class PdfToAgentTests(unittest.TestCase):
    def test_sanitize_name_preserves_unicode(self) -> None:
        self.assertEqual(pdf_to_agent.sanitize_name("工程力学（第4版）"), "工程力学_第4版")

    def test_text_quality_rejects_control_character_artifacts(self) -> None:
        artifact = "h\x07QÆR\x06N«\x7fQ www.bzfxw.com QM\x8d9N\x0b\x8f}"
        self.assertFalse(pdf_to_agent.is_usable_text(artifact))
        self.assertFalse(pdf_to_agent.is_usable_text("www.bzfxw.com"))
        self.assertTrue(pdf_to_agent.is_usable_text("第一章 静力学：力的合成与平衡条件。"))

    def test_pypdf_page_range_preserves_physical_page_numbers(self) -> None:
        with patch.object(pdf_to_agent, "load_pypdf_reader", return_value=FakeReader):
            pages = pdf_to_agent.extract_pages_with_pypdf(
                Path("source.pdf"),
                page_range=(2, 3),
            )
        self.assertEqual([(page.page, page.text) for page in pages], [(2, "two"), (3, "three")])

    def test_pypdf_page_range_rejects_pages_past_end(self) -> None:
        with patch.object(pdf_to_agent, "load_pypdf_reader", return_value=FakeReader):
            with self.assertRaisesRegex(ValueError, "exceeds PDF page count"):
                pdf_to_agent.extract_pages_with_pypdf(
                    Path("source.pdf"),
                    page_range=(3, 4),
                )

    def test_auto_backend_uses_valid_pymupdf_markdown(self) -> None:
        artifact_page = pdf_to_agent.PageRecord(page=1, text="www.bzfxw.com")
        markdown = "第一章 静力学：力的合成与平衡条件。"
        with (
            patch.object(pdf_to_agent, "extract_pages_with_pypdf", return_value=[artifact_page]),
            patch.object(pdf_to_agent, "extract_markdown_with_pymupdf4llm", return_value=markdown),
        ):
            result = pdf_to_agent.extract_with_best_available_backend(
                pdf_path=Path("source.pdf"),
                requested_backend="auto",
                output_root=Path("output"),
                runner_python=None,
                marker_command="marker_single",
                force_ocr=False,
                page_range=(1, 1),
            )
        self.assertEqual(result.backend_used, "pymupdf4llm")
        self.assertFalse(result.requires_ocr)

    def test_docling_uses_project_local_model_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            model_dir = project_root / ".docling-models"
            model_dir.mkdir()
            with patch.dict(os.environ, {}, clear=True):
                configured = pdf_to_agent.configure_docling_artifacts_path(project_root)

                self.assertEqual(configured, model_dir.resolve())
                self.assertEqual(
                    os.environ[pdf_to_agent.DOCLING_ARTIFACTS_ENV],
                    str(model_dir.resolve()),
                )

    def test_docling_keeps_explicit_model_path(self) -> None:
        explicit_path = Path("custom-docling-models")
        with patch.dict(
            os.environ,
            {pdf_to_agent.DOCLING_ARTIFACTS_ENV: str(explicit_path)},
            clear=True,
        ):
            configured = pdf_to_agent.configure_docling_artifacts_path(Path("unused"))

        self.assertEqual(configured, explicit_path)

    def test_docling_exports_real_physical_page_boundaries(self) -> None:
        pages = pdf_to_agent.extract_docling_page_records(FakeDoclingDocument())

        self.assertEqual(
            [(page.page, page.text) for page in pages],
            [(11, "第十一页正文"), (12, "第十二页正文")],
        )

    def test_unlimited_ocr_fallback_replaces_only_a_better_problem_page(self) -> None:
        strong_text = "静力学研究力系的简化和平衡条件。" * 8
        replacement_text = "题图包含四种刚架结构、载荷、支座和尺寸标注。" * 6
        extraction = pdf_to_agent.ExtractionResult(
            backend_used="docling",
            pages=[
                pdf_to_agent.PageRecord(page=1, text=strong_text, backend="docling"),
                pdf_to_agent.PageRecord(page=2, text="<!-- image -->", backend="docling"),
            ],
            markdown="original markdown",
            requires_ocr=False,
            notes=[],
        )
        config = unlimited_ocr_backend.UnlimitedOcrConfig(
            server_url="http://127.0.0.1:10000"
        )
        with patch.object(
            pdf_to_agent,
            "extract_pages_with_unlimited_ocr",
            return_value=[
                unlimited_ocr_backend.UnlimitedOcrPageResult(
                    page=2,
                    text=replacement_text,
                )
            ],
        ) as mocked_extract:
            result = pdf_to_agent.apply_unlimited_ocr_fallback(
                extraction=extraction,
                pdf_path=Path("book.pdf"),
                page_range=(1, 2),
                config=config,
                min_chars=80,
            )

        mocked_extract.assert_called_once()
        self.assertEqual(mocked_extract.call_args.kwargs["page_numbers"], [2])
        self.assertEqual(result.pages[0].text, strong_text)
        self.assertEqual(result.pages[1].text, replacement_text)
        self.assertEqual(result.pages[1].backend, "unlimited-ocr")
        self.assertEqual(result.fallback["replaced_pages"], [2])
        self.assertEqual(result.backend_used, "docling+unlimited-ocr")
        self.assertIsNone(result.markdown)

    def test_unlimited_ocr_fallback_keeps_better_primary_text(self) -> None:
        primary_text = "工程力学正文内容完整，包含力的平衡条件和计算步骤。" * 5
        extraction = pdf_to_agent.ExtractionResult(
            backend_used="docling",
            pages=[pdf_to_agent.PageRecord(page=11, text=primary_text)],
            markdown="primary",
            requires_ocr=False,
            notes=[],
        )
        config = unlimited_ocr_backend.UnlimitedOcrConfig(
            server_url="http://127.0.0.1:10000"
        )
        with patch.object(
            pdf_to_agent,
            "extract_pages_with_unlimited_ocr",
            return_value=[
                unlimited_ocr_backend.UnlimitedOcrPageResult(page=11, text="图1-1")
            ],
        ):
            result = pdf_to_agent.apply_unlimited_ocr_fallback(
                extraction=extraction,
                pdf_path=Path("book.pdf"),
                page_range=(11, 11),
                config=config,
                min_chars=500,
            )

        self.assertEqual(result.pages[0].text, primary_text)
        self.assertEqual(result.fallback["replaced_pages"], [])
        self.assertEqual(result.backend_used, "docling")
        self.assertEqual(result.markdown, "primary")


class BuildCorpusTests(unittest.TestCase):
    def test_image_only_page_is_preserved_without_a_text_chunk(self) -> None:
        page = build_llm_corpus.make_corpus_page(
            row={"page": 106, "text": "<!-- image -->"},
            source_file="book.pdf",
            domain="mechanics",
        )

        self.assertEqual(page["page"], 106)
        self.assertEqual(page["text"], "")
        self.assertEqual(page["token_estimate"], 0)
        self.assertIn("contains_image_placeholders", page["quality_flags"])
        self.assertEqual(build_llm_corpus.make_chunks_from_pages([page]), [])


class PipelineTests(unittest.TestCase):
    def make_fake_converter(self, *, empty: bool = False):
        def fake_convert_pdf(
            *,
            pdf_path: Path,
            output_root: Path,
            requested_backend: str,
            chunk_size: int,
            overlap: int,
            runner_python: str | None,
            marker_command: str,
            force_ocr: bool,
            page_range: tuple[int, int] | None,
            unlimited_ocr_server_url: str,
            unlimited_ocr_model: str,
            unlimited_ocr_fallback: bool,
            unlimited_ocr_min_chars: int,
            unlimited_ocr_dpi: int,
            unlimited_ocr_timeout: int,
        ) -> Path:
            del (
                runner_python,
                marker_command,
                force_ocr,
                unlimited_ocr_server_url,
                unlimited_ocr_model,
                unlimited_ocr_fallback,
                unlimited_ocr_min_chars,
                unlimited_ocr_dpi,
                unlimited_ocr_timeout,
            )
            output_dir = output_root / pdf_to_agent.sanitize_name(pdf_path.stem)
            output_dir.mkdir(parents=True, exist_ok=True)
            text = "" if empty else ("第一章 静力学。力的合成与平衡条件。" * 6)
            pages = [] if empty else [{"source_file": pdf_path.name, "page": 1, "text": text}]
            (output_dir / "document.md").write_text(
                f"# {pdf_path.name}\n\n{text}\n",
                encoding="utf-8",
            )
            (output_dir / "document.txt").write_text(text, encoding="utf-8")
            write_jsonl(output_dir / "pages.jsonl", pages)
            write_jsonl(output_dir / "chunks.jsonl", [])
            manifest = {
                "source_file": pdf_path.name,
                "source_path": str(pdf_path),
                "backend_requested": requested_backend,
                "backend_used": "fake",
                "page_count": len(pages),
                "non_empty_pages": len(pages),
                "usable_pages": len(pages),
                "chunk_count": 0,
                "chunk_size": chunk_size,
                "chunk_overlap": overlap,
                "requires_ocr": empty,
                "notes": ["OCR backend unavailable"] if empty else [],
                "runtime_options": {"page_range": list(page_range) if page_range else []},
            }
            (output_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return output_dir

        return fake_convert_pdf

    def test_complete_pipeline_builds_stable_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pdf_path = root / "工程力学（静力学）.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake")

            with patch.object(pdf2md, "convert_pdf", side_effect=self.make_fake_converter()):
                job_dir = pdf2md.run_pipeline(
                    pdf_path=pdf_path,
                    output_root=root / "output",
                    language="zh",
                    domain="mechanics",
                )

            self.assertEqual(job_dir.name, "工程力学_静力学")
            self.assertTrue((job_dir / "document.md").is_file())
            self.assertTrue((job_dir / "corpus" / "corpus_card.json").is_file())
            self.assertTrue((job_dir / "corpus_clean" / "corpus_card.json").is_file())
            self.assertTrue((job_dir / "qa_report.md").is_file())
            self.assertTrue((job_dir / "qa_report.json").is_file())
            manifest = pdf2md.read_json(job_dir / "pipeline_manifest.json")
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["steps"]["qa"]["qa_status"], "passed")
            self.assertEqual(manifest["steps"]["clean"]["status"], "completed")
            clean_card = pdf2md.read_json(job_dir / "corpus_clean" / "corpus_card.json")
            self.assertEqual(clean_card["language"], "zh")
            self.assertEqual(clean_card["domain"], "mechanics")

    def test_empty_extraction_fails_with_diagnostic_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pdf_path = root / "scan.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake")

            with patch.object(
                pdf2md,
                "convert_pdf",
                side_effect=self.make_fake_converter(empty=True),
            ):
                with self.assertRaisesRegex(pdf2md.PipelineError, "No usable page text"):
                    pdf2md.run_pipeline(pdf_path=pdf_path, output_root=root / "output")

            manifest = pdf2md.read_json(root / "output" / "scan" / "pipeline_manifest.json")
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["error"]["type"], "PipelineError")
            self.assertIn("OCR backend unavailable", manifest["warnings"])
            qa = pdf2md.read_json(root / "output" / "scan" / "qa_report.json")
            self.assertEqual(qa["status"], "failed")

    def test_force_preserves_unknown_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pdf_path = root / "book.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake")
            output_root = root / "output"

            with patch.object(pdf2md, "convert_pdf", side_effect=self.make_fake_converter()):
                job_dir = pdf2md.run_pipeline(
                    pdf_path=pdf_path,
                    output_root=output_root,
                    stop_after="extract",
                )
            unknown_file = job_dir / "review-notes.txt"
            unknown_file.write_text("keep me", encoding="utf-8")

            with patch.object(pdf2md, "convert_pdf", side_effect=self.make_fake_converter()):
                with self.assertRaisesRegex(pdf2md.PipelineError, "Output already exists"):
                    pdf2md.run_pipeline(
                        pdf_path=pdf_path,
                        output_root=output_root,
                        stop_after="extract",
                    )
                pdf2md.run_pipeline(
                    pdf_path=pdf_path,
                    output_root=output_root,
                    stop_after="extract",
                    force=True,
                )

            self.assertEqual(unknown_file.read_text(encoding="utf-8"), "keep me")

    def test_pipeline_integrates_visual_qa_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pdf_path = root / "book.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake")

            def fake_visual_qa(**kwargs):
                job_dir = kwargs["job_dir"]
                assets_dir = job_dir / "qa_assets"
                assets_dir.mkdir(parents=True, exist_ok=True)
                (assets_dir / "contact_sheet.png").write_bytes(b"png")
                report = {
                    "status": "warning",
                    "selected_pages": [1],
                    "flagged_pages": [1],
                    "flag_counts": {"multi_column_review": 1},
                    "outputs": {
                        "contact_sheet": "qa_assets/contact_sheet.png",
                        "pages_directory": "qa_assets/pages",
                    },
                }
                (job_dir / "visual_qa.json").write_text(
                    json.dumps(report),
                    encoding="utf-8",
                )
                return report

            with (
                patch.object(pdf2md, "convert_pdf", side_effect=self.make_fake_converter()),
                patch.object(pdf2md, "generate_visual_qa", side_effect=fake_visual_qa),
            ):
                job_dir = pdf2md.run_pipeline(
                    pdf_path=pdf_path,
                    output_root=root / "output",
                    stop_after="extract",
                    run_visual_qa=True,
                )

            manifest = pdf2md.read_json(job_dir / "pipeline_manifest.json")
            self.assertEqual(manifest["status"], "completed_with_warnings")
            self.assertEqual(manifest["steps"]["visual_qa"]["status"], "completed")
            self.assertEqual(manifest["steps"]["qa"]["qa_status"], "warning")
            qa = pdf2md.read_json(job_dir / "qa_report.json")
            self.assertEqual(qa["visual"]["flagged_pages"], [1])

    def test_pipeline_records_visual_qa_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pdf_path = root / "book.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake")
            with (
                patch.object(pdf2md, "convert_pdf", side_effect=self.make_fake_converter()),
                patch.object(
                    pdf2md,
                    "generate_visual_qa",
                    side_effect=RuntimeError("renderer unavailable"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "renderer unavailable"):
                    pdf2md.run_pipeline(
                        pdf_path=pdf_path,
                        output_root=root / "output",
                        stop_after="extract",
                        run_visual_qa=True,
                    )

            manifest = pdf2md.read_json(root / "output" / "book" / "pipeline_manifest.json")
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["steps"]["visual_qa"]["status"], "failed")
            self.assertIn("renderer unavailable", manifest["steps"]["visual_qa"]["error"])


class QaReportTests(unittest.TestCase):
    def make_bundle(self, root: Path, pages: list[dict], page_range: list[int]) -> Path:
        job_dir = root / "book"
        job_dir.mkdir(parents=True)
        manifest = {
            "source_file": "book.pdf",
            "backend_requested": "docling",
            "backend_used": "docling",
            "page_count": page_range[1] - page_range[0] + 1,
            "non_empty_pages": len(pages),
            "usable_pages": len(pages),
            "requires_ocr": False,
            "runtime_options": {"page_range": page_range},
        }
        (job_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False),
            encoding="utf-8",
        )
        write_jsonl(job_dir / "pages.jsonl", pages)
        return job_dir

    def test_report_flags_missing_and_out_of_order_pages(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            text = "静力学研究力系的简化与平衡条件。" * 8
            job_dir = self.make_bundle(
                root,
                [
                    {"page": 3, "text": text},
                    {"page": 1, "text": text},
                ],
                [1, 3],
            )
            report = qa_report.generate_qa_report(job_dir=job_dir)
            self.assertEqual(report["status"], "warning")
            self.assertEqual(report["pages"]["missing_page_records"], [2])
            self.assertTrue(report["pages"]["sequence_issue"])

    def test_report_counts_figure_formula_and_table_assets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            text = "静力学研究力系的简化与平衡条件。" * 8
            job_dir = self.make_bundle(root, [{"page": 1, "text": text}], [1, 1])
            (job_dir / "assets").mkdir()
            (job_dir / "assets" / "figure.png").write_bytes(b"png")
            (job_dir / "assets" / "equation.png").write_bytes(b"png")
            write_jsonl(
                job_dir / "figures.jsonl",
                [
                    {"physical_page": 1, "asset_path": "assets/figure.png"},
                    {"physical_page": 1, "caption": "图1-2"},
                ],
            )
            write_jsonl(
                job_dir / "equations.jsonl",
                [
                    {
                        "physical_page": 1,
                        "asset_path": "assets/equation.png",
                        "latex": "F=ma",
                        "latex_review_required": True,
                    }
                ],
            )
            write_jsonl(
                job_dir / "layout_blocks.jsonl",
                [{"physical_page": 1, "block_type": "table"}],
            )

            report = qa_report.generate_qa_report(job_dir=job_dir)
            self.assertEqual(report["status"], "warning")
            self.assertEqual(report["assets"]["figures"]["assets_existing"], 1)
            self.assertEqual(report["assets"]["figures"]["unmatched_or_missing_asset"], 1)
            self.assertEqual(report["assets"]["equations"]["review_required"], 1)
            self.assertEqual(report["assets"]["layout"]["table_assets_missing"], 1)


class VisualQaTests(unittest.TestCase):
    def test_contact_sheet_columns_keep_four_pages_compact(self) -> None:
        self.assertEqual(visual_qa.choose_contact_sheet_columns(1), 1)
        self.assertEqual(visual_qa.choose_contact_sheet_columns(3), 3)
        self.assertEqual(visual_qa.choose_contact_sheet_columns(4), 2)
        self.assertEqual(visual_qa.choose_contact_sheet_columns(12), 3)

    def test_select_visual_pages_combines_representative_and_issue_pages(self) -> None:
        qa = {
            "pages": {
                "low_quality_pages": [5, 7],
                "reading_order_review_pages": [],
                "empty_pages": [],
                "missing_page_records": [3],
            }
        }
        manifest = {"runtime_options": {"page_range": [1, 9]}}
        selected = visual_qa.select_visual_pages(
            qa_report=qa,
            extraction_manifest=manifest,
            page_count=10,
            sample_limit=6,
        )
        self.assertEqual(selected, [1, 5, 9, 7, 3])

    def test_parse_page_list_supports_ranges_and_deduplication_at_selection(self) -> None:
        pages = visual_qa.parse_page_list("1,3-5,5")
        selected = visual_qa.select_visual_pages(
            qa_report={"pages": {}},
            extraction_manifest={},
            page_count=4,
            sample_limit=10,
            explicit_pages=pages,
        )
        self.assertEqual(selected, [1, 3, 4])


class UnlimitedOcrBackendTests(unittest.TestCase):
    def test_parse_non_streaming_openai_response(self) -> None:
        raw = json.dumps(
            {"choices": [{"message": {"content": "# 标题\n\n正文"}}]},
            ensure_ascii=False,
        )
        self.assertEqual(
            unlimited_ocr_backend.parse_openai_response(raw),
            "# 标题\n\n正文",
        )

    def test_parse_streaming_openai_response(self) -> None:
        raw = "\n".join(
            [
                'data: {"choices":[{"delta":{"content":"正文"}}]}',
                'data: {"choices":[{"delta":{"content":"续页"}}]}',
                "data: [DONE]",
            ]
        )
        self.assertEqual(
            unlimited_ocr_backend.parse_openai_response(raw),
            "正文续页",
        )

    def test_visually_blank_page_is_not_sent_to_the_model(self) -> None:
        config = unlimited_ocr_backend.UnlimitedOcrConfig(
            server_url="http://127.0.0.1:10000"
        )
        requester = Mock(return_value="不应调用")
        with patch.object(
            unlimited_ocr_backend,
            "render_pdf_pages",
            return_value=[
                unlimited_ocr_backend.RenderedPage(
                    page=177,
                    image_png=b"png",
                    ink_ratio=0.0,
                )
            ],
        ):
            results = unlimited_ocr_backend.extract_pages(
                pdf_path=Path("book.pdf"),
                page_numbers=[177],
                config=config,
                requester=requester,
            )

        requester.assert_not_called()
        self.assertEqual(results[0].error, "visually_blank_skipped")


if __name__ == "__main__":
    unittest.main()
