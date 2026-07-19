"""Client for an OpenAI-compatible Unlimited-OCR inference server."""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


DEFAULT_MODEL = "Unlimited-OCR"
DEFAULT_PROMPT = "document parsing."
SERVER_URL_ENV = "UNLIMITED_OCR_SERVER_URL"
API_KEY_ENV = "UNLIMITED_OCR_API_KEY"


@dataclass(frozen=True)
class UnlimitedOcrConfig:
    server_url: str
    model: str = DEFAULT_MODEL
    prompt: str = DEFAULT_PROMPT
    image_mode: str = "gundam"
    dpi: int = 300
    timeout: int = 1200

    @property
    def configured(self) -> bool:
        return bool(self.server_url.strip())

    @property
    def endpoint(self) -> str:
        base = self.server_url.strip().rstrip("/")
        if base.endswith("/v1/chat/completions"):
            return base
        return f"{base}/v1/chat/completions"


@dataclass
class UnlimitedOcrPageResult:
    page: int
    text: str
    error: str = ""


@dataclass
class RenderedPage:
    page: int
    image_png: bytes
    ink_ratio: float


def make_config(
    *,
    server_url: str = "",
    model: str = DEFAULT_MODEL,
    image_mode: str = "gundam",
    dpi: int = 300,
    timeout: int = 1200,
) -> UnlimitedOcrConfig:
    return UnlimitedOcrConfig(
        server_url=server_url.strip() or os.environ.get(SERVER_URL_ENV, "").strip(),
        model=model,
        image_mode=image_mode,
        dpi=dpi,
        timeout=timeout,
    )


def build_payload(image_png: bytes, config: UnlimitedOcrConfig) -> dict[str, Any]:
    encoded = base64.b64encode(image_png).decode("ascii")
    return {
        "model": config.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": config.prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded}"},
                    },
                ],
            }
        ],
        "temperature": 0,
        "skip_special_tokens": False,
        "stream": False,
        "images_config": {"image_mode": config.image_mode},
    }


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def parse_openai_response(raw_body: str) -> str:
    body = raw_body.strip()
    if not body:
        return ""

    if body.startswith("data:"):
        chunks: list[str] = []
        for line in body.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if not data or data == "[DONE]":
                continue
            payload = json.loads(data)
            choice = payload.get("choices", [{}])[0]
            chunks.append(_content_to_text(choice.get("delta", {}).get("content", "")))
        return "".join(chunks)

    payload = json.loads(body)
    choice = payload.get("choices", [{}])[0]
    if "message" in choice:
        return _content_to_text(choice.get("message", {}).get("content", ""))
    return _content_to_text(choice.get("text", ""))


def request_page(payload: dict[str, Any], config: UnlimitedOcrConfig) -> str:
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        config.endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=config.timeout) as response:
        raw_body = response.read().decode("utf-8", errors="replace")
    return parse_openai_response(raw_body)


def render_pdf_pages(
    pdf_path: Path,
    page_numbers: list[int],
    dpi: int,
) -> list[RenderedPage]:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError("Unlimited-OCR rendering requires pypdfium2.") from exc

    document = pdfium.PdfDocument(str(pdf_path))
    try:
        page_count = len(document)
        rendered: list[RenderedPage] = []
        scale = dpi / 72
        for page_number in page_numbers:
            if page_number < 1 or page_number > page_count:
                raise ValueError(
                    f"Unlimited-OCR page {page_number} exceeds PDF page count {page_count}."
                )
            page = document[page_number - 1]
            bitmap = None
            try:
                bitmap = page.render(scale=scale)
                image = bitmap.to_pil().convert("RGB").copy()
                gray = image.convert("L")
                histogram = gray.histogram()
                total = max(1, sum(histogram))
                ink_ratio = sum(histogram[:245]) / total
                gray.close()
                buffer = io.BytesIO()
                image.save(buffer, format="PNG", optimize=True)
                image.close()
                rendered.append(
                    RenderedPage(
                        page=page_number,
                        image_png=buffer.getvalue(),
                        ink_ratio=ink_ratio,
                    )
                )
            finally:
                if bitmap is not None and hasattr(bitmap, "close"):
                    bitmap.close()
                if hasattr(page, "close"):
                    page.close()
        return rendered
    finally:
        if hasattr(document, "close"):
            document.close()


def extract_pages(
    *,
    pdf_path: Path,
    page_numbers: list[int],
    config: UnlimitedOcrConfig,
    requester: Callable[[dict[str, Any], UnlimitedOcrConfig], str] | None = None,
) -> list[UnlimitedOcrPageResult]:
    if not config.configured:
        raise RuntimeError(
            "Unlimited-OCR server is not configured. Set --unlimited-ocr-server-url "
            f"or {SERVER_URL_ENV}."
        )
    if config.dpi <= 0:
        raise ValueError("Unlimited-OCR DPI must be positive.")
    if config.timeout <= 0:
        raise ValueError("Unlimited-OCR timeout must be positive.")

    request_impl = requester or request_page
    results: list[UnlimitedOcrPageResult] = []
    for rendered_page in render_pdf_pages(pdf_path, page_numbers, config.dpi):
        if rendered_page.ink_ratio < 0.003:
            results.append(
                UnlimitedOcrPageResult(
                    page=rendered_page.page,
                    text="",
                    error="visually_blank_skipped",
                )
            )
            continue
        try:
            text = request_impl(
                build_payload(rendered_page.image_png, config),
                config,
            ).strip()
            results.append(
                UnlimitedOcrPageResult(page=rendered_page.page, text=text)
            )
        except Exception as exc:
            results.append(
                UnlimitedOcrPageResult(
                    page=rendered_page.page,
                    text="",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    return results
