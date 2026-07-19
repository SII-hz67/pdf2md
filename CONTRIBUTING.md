# Contributing

Thank you for helping improve the project.

## Development setup

1. Create a Python 3.11 virtual environment.
2. Install `requirements.txt`.
3. Download the Docling model bundle only when running integration conversions. Unit tests do not require model weights.
4. Run the test suite before submitting a change:

```bash
python -m unittest discover -s tests -v
```

## Pull requests

- Keep changes focused and include tests for new parsing or QA behavior.
- Do not commit source PDFs, model weights, OCR service credentials, generated corpora, or output directories.
- Use synthetic or redistributable fixtures only.
- Describe any OCR backend, operating-system, or model-version assumptions in the pull request.
- For layout changes, include a visual comparison while keeping copyrighted source pages out of the repository.

## Reporting bugs

Include the command, Python version, backend, relevant QA report, and a minimal reproducible sample that you are allowed to share. Remove confidential document content and credentials first.
