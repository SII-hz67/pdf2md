# PDF LLM Toolkit

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

English | [简体中文](README.md)

Convert born-digital or scanned PDFs into readable Markdown, structured page data, and corpora suitable for LLM and RAG workflows.

The project goes beyond plain text extraction. It aims to preserve physical page numbers, reading order, figures, display equations, and evidence for output validation. The core pipeline does not contain document-specific rules hard-coded for paper titles, authors, or known equations.

If this project helps you, please consider giving it a Star on GitHub. Stars support the maintenance of the project but are not required to use it.

## Features

- Detect whether a PDF has a usable text layer and enable Docling OCR for scanned or low-quality text-layer pages.
- Recover multi-column reading order from the Docling document tree while preserving physical page numbers.
- Crop and embed paper figures automatically, with traceable layout blocks and asset metadata.
- Convert display equations to LaTeX with CodeFormulaV2 instead of inserting equation screenshots into the final Markdown.
- Use native PDF text inside equation regions to repair split words, near-match OCR errors, equation numbers, and trailing noise.
- Normalize variables, subscripts, superscripts, Greek letters, and adjacent mathematical expressions as inline LaTeX.
- Normalize abstracts, keywords, epigraphs, cross-column lists, and reference sections.
- Generate page, figure, equation, citation, and layout-check reports so that questionable output can be found quickly.

The automated test suite covers the unified pipeline, paper conversion, equation output, references, reading order, and layout checks.

## Pipeline

```text
PDF
  -> Text-layer quality detection
  -> Docling OCR / document tree / physical layout
  -> CodeFormulaV2 display-equation LaTeX
  -> Figure cropping from the source PDF
  -> Generic prose, citation, and equation normalization
  -> Markdown + JSONL + conversion check reports
```

`paper2md.py` processes complete academic papers. `pdf2md.py` handles general PDFs, corpus generation, and staged processing.

## Requirements

- Python 3.10 or later; Python 3.11 is recommended.
- Windows, Linux, or macOS.
- Docling models must be downloaded before first use. Model weights are not committed to Git.
- GitHub Actions runs only automated tests that do not require model weights.

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the Docling models for offline use:

```powershell
.\.venv\Scripts\docling-tools.exe models download `
  -o .\.docling-models `
  layout tableformer rapidocr code_formula
```

The project discovers `.docling-models` automatically. You can also set `DOCLING_ARTIFACTS_PATH` to use a different model directory.

## Quick Start: Paper to Markdown

```powershell
python paper2md.py "C:\path\to\paper.pdf" `
  --output-root output\papers
```

Default behavior:

- `--ocr-mode auto`: skip full-page OCR when a reliable text layer is available and enable OCR automatically for scanned pages.
- `--formula-mode required`: fail clearly if the equation model is unavailable instead of silently omitting equations.
- Convert at most 12 physical pages per batch, then merge them by physical page number to reduce memory use for long papers.

Convert only part of a document:

```powershell
python paper2md.py "C:\path\to\paper.pdf" `
  --page-range 1-20 `
  --output-root output\papers
```

Typical output:

```text
output/papers/<document>/
  document.md
  source_document.md
  layout_blocks.jsonl
  paper_pipeline.json
  qa_report.md
  qa_report.json
  figure_contact_sheet.png
  assets/
```

## Quick Start: General PDF and LLM Corpus

```powershell
python pdf2md.py "C:\path\to\document.pdf" `
  --backend docling `
  --language en `
  --domain general_pdf
```

Typical output:

```text
output/<document>/
  document.md
  document.txt
  pages.jsonl
  chunks.jsonl
  manifest.json
  pipeline_manifest.json
  qa_report.md
  qa_report.json
  corpus/
  corpus_clean/
```

Use `--stop-after extract` or `--stop-after corpus` to run only part of the pipeline. Existing output is protected by default; pass `--force` only when you want the pipeline to replace files it manages.

## Scanned PDFs

Docling OCR is enabled automatically for scanned PDFs and PDFs with a low-quality text layer. Override the automatic decision with:

```text
--ocr-mode on
--ocr-mode off
```

Clear scans at 200–300 DPI usually produce good results. After conversion, use the reports below to review the output quickly.

## Output Validation

Each conversion produces two check files:

- `qa_report.md`: a human-readable report listing pages or content that may need review.
- `qa_report.json`: the same check information in a machine-readable format.

QA in these filenames means Quality Assurance. It is not a separate conversion workflow and does not require a specialized acceptance process. The checks focus on:

- missing, duplicate, blank, or weak-text pages;
- garbled text-layer content and control characters;
- figure, equation, and placeholder counts;
- unresolved display equations or possible OCR noise;
- reference numbering and cross-column continuations;
- possible reading-order issues.

Generate preview images for representative pages:

```powershell
python pdf2md.py "C:\path\to\document.pdf" `
  --backend docling `
  --visual-qa `
  --visual-sample-limit 12
```

When the report finds no issues, all automated checks have passed. For important documents, it is still a good idea to open the generated Markdown and representative page previews to confirm the final result.

## Testing

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs source compilation checks and the complete unit test suite.

## Key Files

- `paper2md.py`: one-command academic paper conversion.
- `build_paper_readable_md.py`: paper structure, equation, figure, and reference normalization.
- `pdf2md.py`: unified pipeline from general PDFs to corpora.
- `pdf_to_agent.py`: text-layer and Docling backend orchestration.
- `export_docling_layout_blocks.py`: export of Docling document-tree layout blocks.
- `qa_report.py`: generation of text and asset check reports.
- `visual_qa.py`: representative page previews and layout metrics.
- `tests/`: unit and regression tests.

See `PDF_TO_CORPUS_GUIDE.md` for more detailed design and usage notes.

## License

Code and project documentation owned by this project are licensed under the [Apache License 2.0](LICENSE).

Third-party dependencies and model weights remain subject to their respective licenses. Input PDFs, papers, textbooks, and content generated from them do not automatically receive an Apache-2.0 license by being processed with this project. Users are responsible for confirming that they have the necessary rights to process, use, and redistribute their materials.

See `SECURITY.md` for security and privacy information and `CONTRIBUTING.md` for contribution guidelines.
