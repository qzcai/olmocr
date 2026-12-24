"""olmOCR-Bench runner for Azure ML-hosted Cohere Parse v5 (``parse-v5.0``).

Cohere Parse v5 accepts page images rather than PDFs, so this runner rasterizes
the requested PDF page with ``pypdfium2`` at 150 DPI (proportionally capped to
Cohere's 50,000,000-pixel decoded limit), encodes it as a base64 data URI, and
submits it to ``POST /v2/parse`` using Microsoft Entra authentication.

Environment:
    COHERE_API_ENDPOINT   required HTTPS ``/v2/parse`` URL.
    COHERE_MODEL_GROUP    required ``azureml-model-group`` header value.
    COHERE_AUTH_MODE      optional ``default`` (excludes VM managed identity) or
                          ``azure_cli`` (default: ``default``).
    COHERE_TIMEOUT_S      optional HTTP timeout in seconds (default: ``180``).

Usage from the bench harness:
    python -m olmocr.bench.convert cohere --dir ./olmOCR-bench/bench_data
"""

from __future__ import annotations

import base64
from contextlib import closing
import io
import math
import os
import threading
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from PIL import Image
import pypdfium2 as pdfium

COHERE_MODEL = "parse-v5.0"
COHERE_OUTPUT_FORMAT = "markdown"
AZURE_ML_SCOPE = "https://ml.azure.com/.default"
DEFAULT_RENDER_DPI = 150.0
MAX_IMAGE_PIXELS = 50_000_000
DEFAULT_TIMEOUT_S = 180.0
MAX_RETRIES = 6
BASE_BACKOFF_S = 2.0
MAX_BACKOFF_S = 60.0
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
TOKEN_REFRESH_MARGIN_S = 60.0

_PDF_RENDER_LOCK = threading.Lock()
_TOKEN_PROVIDERS_LOCK = threading.Lock()
_TOKEN_PROVIDERS: dict[str, _EntraTokenProvider] = {}


def _validate_endpoint(endpoint: str) -> str:
    value = endpoint.strip()
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"COHERE_API_ENDPOINT must be an https URL, got: {endpoint!r}")
    return value


def _build_credential(auth_mode: str) -> Any:
    from azure.identity import AzureCliCredential, DefaultAzureCredential

    mode = auth_mode.strip().lower() or "default"
    if mode == "azure_cli":
        return AzureCliCredential()
    if mode == "default":
        return DefaultAzureCredential(exclude_managed_identity_credential=True)
    raise ValueError(f"Unsupported COHERE_AUTH_MODE: {auth_mode!r}. Expected 'default' or 'azure_cli'.")


class _EntraTokenProvider:
    def __init__(self, auth_mode: str) -> None:
        self._auth_mode = auth_mode
        self._credential: Any | None = None
        self._token: str | None = None
        self._expires_on: float = 0.0
        self._lock = threading.Lock()

    def get_token(self) -> str:
        now = time.time()
        with self._lock:
            if self._token and now + TOKEN_REFRESH_MARGIN_S < self._expires_on:
                return self._token
            if self._credential is None:
                self._credential = _build_credential(self._auth_mode)
            access_token = self._credential.get_token(AZURE_ML_SCOPE)
            self._token = access_token.token
            self._expires_on = float(access_token.expires_on)
            return self._token


def _get_token_provider(auth_mode: str) -> _EntraTokenProvider:
    mode = auth_mode.strip().lower() or "default"
    with _TOKEN_PROVIDERS_LOCK:
        provider = _TOKEN_PROVIDERS.get(mode)
        if provider is None:
            provider = _EntraTokenProvider(mode)
            _TOKEN_PROVIDERS[mode] = provider
        return provider


def _render_pdf_page_to_data_uri(
    pdf_path: str,
    page_num: int = 1,
    *,
    dpi: float = DEFAULT_RENDER_DPI,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> str:
    """Render a 1-based PDF page to a base64 image data URI within Cohere's pixel limit."""
    if page_num < 1:
        raise ValueError(f"page_num must be >= 1, got {page_num}")

    with _PDF_RENDER_LOCK:
        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            if page_num > len(doc):
                raise ValueError(
                    f"Page {page_num} does not exist in the PDF. PDF has {len(doc)} pages."
                )
            page = doc[page_num - 1]
            try:
                width_pt, height_pt = page.get_size()
                scale = dpi / 72.0
                est_pixels = (width_pt * scale) * (height_pt * scale)
                resized = False
                if est_pixels > max_pixels and est_pixels > 0:
                    scale *= math.sqrt(max_pixels / est_pixels) * 0.999
                    resized = True
                bitmap = page.render(scale=scale)
                try:
                    image = bitmap.to_pil().convert("RGB")
                finally:
                    bitmap.close()
            finally:
                page.close()

    if image.width * image.height > max_pixels:
        ratio = math.sqrt(max_pixels / (image.width * image.height))
        new_width = max(1, int(math.floor(image.width * ratio)))
        new_height = max(1, int(math.floor(image.height * ratio)))
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        resized = True

    buffer = io.BytesIO()
    if resized:
        image.save(buffer, format="JPEG", quality=95)
        mime = "image/jpeg"
    else:
        image.save(buffer, format="PNG")
        mime = "image/png"
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            parsed = float(retry_after)
            if parsed > 0:
                return min(parsed, MAX_BACKOFF_S)
        except ValueError:
            pass
    return min(BASE_BACKOFF_S * (2.0**attempt), MAX_BACKOFF_S)


def _extract_markdown(payload: dict[str, Any]) -> str:
    pages = payload.get("pages")
    if not isinstance(pages, list) or not pages:
        raise RuntimeError(f"Unexpected Cohere response (missing pages): {payload!r}")
    first_page = pages[0]
    if not isinstance(first_page, dict):
        raise RuntimeError(f"Unexpected Cohere response page entry: {first_page!r}")
    markdown_obj = first_page.get("markdown")
    if isinstance(markdown_obj, dict) and isinstance(markdown_obj.get("content"), str):
        return markdown_obj["content"]
    if isinstance(markdown_obj, str):
        return markdown_obj
    raise RuntimeError(f"Unexpected Cohere response (missing markdown.content): {first_page!r}")


def _parse_image_data_uri(
    data_uri: str,
    *,
    endpoint: str,
    model_group: str,
    token_provider: _EntraTokenProvider,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    client: httpx.Client | None = None,
) -> str:
    body = {
        "model": COHERE_MODEL,
        "document": {
            "type": "image_url",
            "image_url": data_uri,
        },
        "output_format": COHERE_OUTPUT_FORMAT,
    }
    own_client = client is None
    http_client = client or httpx.Client(timeout=timeout_s)
    try:
        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            headers = {
                "Authorization": f"Bearer {token_provider.get_token()}",
                "azureml-model-group": model_group,
                "Content-Type": "application/json",
            }
            try:
                response = http_client.post(endpoint, headers=headers, json=body)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < MAX_RETRIES:
                    time.sleep(_retry_delay(attempt, None))
                    continue
                raise RuntimeError(
                    f"Cohere request failed after {MAX_RETRIES} retries: {exc}"
                ) from exc

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = RuntimeError(
                    f"Cohere HTTP {response.status_code}: {response.text[:300]}"
                )
                if attempt < MAX_RETRIES:
                    time.sleep(_retry_delay(attempt, response.headers.get("retry-after")))
                    continue
                raise last_error

            if response.status_code >= 400:
                raise RuntimeError(
                    f"Cohere HTTP {response.status_code}: {response.text[:500]}"
                )

            return _extract_markdown(response.json())

        assert last_error is not None
        raise last_error
    finally:
        if own_client:
            http_client.close()


def run_cohere(pdf_path: str, page_num: int = 1) -> str:
    """Convert a PDF page to Markdown using Azure ML-hosted Cohere Parse v5."""
    raw_endpoint = os.getenv("COHERE_API_ENDPOINT", "")
    if not raw_endpoint:
        raise SystemExit("You must specify COHERE_API_ENDPOINT")
    endpoint = _validate_endpoint(raw_endpoint)

    model_group = os.getenv("COHERE_MODEL_GROUP", "").strip()
    if not model_group:
        raise SystemExit("You must specify COHERE_MODEL_GROUP")

    auth_mode = os.getenv("COHERE_AUTH_MODE", "default")
    timeout_s = float(os.getenv("COHERE_TIMEOUT_S", str(DEFAULT_TIMEOUT_S)))

    data_uri = _render_pdf_page_to_data_uri(pdf_path, page_num=page_num)
    token_provider = _get_token_provider(auth_mode)
    return _parse_image_data_uri(
        data_uri,
        endpoint=endpoint,
        model_group=model_group,
        token_provider=token_provider,
        timeout_s=timeout_s,
    )
