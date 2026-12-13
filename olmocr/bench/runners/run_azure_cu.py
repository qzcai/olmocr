"""olmOCR-Bench runner for Azure AI Content Understanding (prebuilt-layout).

Content Understanding (CU) is Azure's newer generative multimodal analysis
service, distinct from the older Document Intelligence (DI). We call it through
the ``azure-ai-contentunderstanding`` SDK: submit the PDF bytes to an analyzer
and read the typed result. The ``prebuilt-layout`` analyzer gives OCR + layout +
tables as Markdown with no LLM/GPT deployment dependency.

The result wraps each page range in a content object with a ``markdown`` string
and (with returnDetails) ``paragraphs``, each with a ``role`` and a single
``span`` (offset+length) into that markdown -- the CU analogue of DI's
paragraphs. We reuse the DI runner's span-based edit-list per content to drop
page header/footer/number paragraphs and reflow the rest, plus an extra
per-paragraph step to unwrap CU's inline hyperlinks. Without paragraphs the
markdown passes through unchanged.

Auth (env): AZURE_CONTENT_UNDERSTANDING_ENDPOINT, AZURE_CONTENT_UNDERSTANDING_KEY.
Optional API version: AZURE_CONTENT_UNDERSTANDING_API_VERSION (otherwise SDK default).

Usage from the bench harness:
    python -m olmocr.bench.convert azure_cu --dir ./olmOCR-bench/bench_data
"""

from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING

from pypdf import PdfReader, PdfWriter

if TYPE_CHECKING:
    from azure.ai.contentunderstanding.models import DocumentContent

_ANALYZER_ID = "prebuilt-layout"

# --- Post-processing: span-based, mirroring the DI runner. -------------------
#
# CU's content carries a ``markdown`` string plus (with returnDetails) a list of
# ``paragraphs``, each with a ``role`` and a single ``span`` (offset+length) into
# that markdown -- the CU analogue of DI's paragraphs. NOTE: CU uses ``span``
# (singular); DI uses ``spans`` (plural). Per content we run the DI edit-list:
# drop page header/footer/number paragraphs and replace every other with its
# cleaned text. Extra vs DI: CU emits structured hyperlinks whose spans cover
# the Markdown link syntax, so those spans are replaced with their visible
# content before paragraph reflow. CU can also serialize a page-header/footer
# figure outside its paragraph span, so figures with a page-boilerplate semantic
# role are removed through their structured figure spans.

# Paragraph roles whose text is page boilerplate the bench expects to be absent.
_DROP_ROLES = {"pageHeader", "pageFooter", "pageNumber"}


def is_hyphen(ch: str) -> bool:
    """True for a hyphen or soft hyphen: a candidate end-of-line word split."""
    return ch in "-\u00ad"


def _apply_edits(text: str, edits: list[tuple[int, int, str]]) -> str:
    """Apply span edits right-to-left, keeping the outer edit on overlap."""
    last_start = len(text)
    ordered = sorted(edits, key=lambda edit: (edit[1], -edit[0]), reverse=True)
    for start, end, replacement in ordered:
        if end > last_start:
            continue
        text = text[:start] + replacement + text[end:]
        last_start = start
    return text


def _enclosing_comment_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Expand a span through its enclosing HTML comment, when present."""
    comment_start = text.rfind("<!--", 0, start + 1)
    if comment_start < 0:
        return start, end
    comment_end = text.find("-->", comment_start + 4)
    if comment_end < end:
        return start, end
    return comment_start, comment_end + 3


def _to_markdown(contents: list[DocumentContent]) -> str:
    """Post-process CU ``contents`` into benchmark Markdown (edit-list, like DI).

    For each content, keep its ``markdown`` verbatim and compute one edit per
    paragraph, located by its ``span`` into the markdown: page
    header/footer/number paragraphs and figures are removed; every other
    paragraph is replaced with its cleaned text (hyperlinks unwrapped, then
    wrapped lines joined, dropping a word-splitting hyphen). Contents without
    ``paragraphs`` (returnDetails off) pass their markdown through unchanged.

    ``contents`` items are CU ``DocumentContent`` objects (attribute access).
    """
    pages = []
    for content in contents or []:
        md = content.markdown or ""
        edits = []  # (start, end, replacement)
        paragraphs = list(content.paragraphs or [])
        hyperlinks = []
        for hyperlink in content.hyperlinks or []:
            if not hyperlink.span:
                continue
            start = hyperlink.span.offset
            end = start + hyperlink.span.length
            hyperlinks.append((start, end, hyperlink.content or ""))

        for figure in content.figures or []:
            if figure.role not in _DROP_ROLES:
                continue
            span = figure.span
            if not span:
                continue
            start = span.offset
            end = start + span.length
            start, end = _enclosing_comment_span(md, start, end)
            edits.append((start, end, ""))

        for paragraph in paragraphs:
            span = paragraph.span  # CU: a single ContentSpan, not a list
            if not span:
                continue
            start = span.offset
            end = span.offset + span.length

            paragraph_link_edits = []
            for link_start, link_end, replacement in hyperlinks:
                if start <= link_start and link_end <= end:
                    paragraph_link_edits.append(
                        (link_start - start, link_end - start, replacement)
                    )

            if paragraph.role in _DROP_ROLES:
                edits.append((start, end, ""))  # remove page boilerplate
                continue

            # Unwrap hyperlinks, then join the paragraph's wrapped lines.
            text = _apply_edits(md[start:end], paragraph_link_edits)
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            joined = lines[0] if lines else ""
            for line in lines[1:]:
                prev, before = joined[-1:], joined[-2:-1]
                if is_hyphen(prev) and before.islower() and line[:1].islower():
                    joined = joined[:-1] + line   # split word -> drop hyphen
                elif is_hyphen(prev) and before.isalnum():
                    joined = joined + line        # compound  -> keep hyphen
                else:
                    joined = joined + " " + line  # ordinary wrap -> single space
            edits.append((start, end, joined))

        page = _apply_edits(md, [*edits, *hyperlinks]).strip()
        if page:
            pages.append(page)

    return "\n\n".join(pages)


def _analyze_cu(pdf_bytes: bytes, endpoint: str, key: str, analyzer_id: str = _ANALYZER_ID):
    """Analyze PDF bytes with a CU analyzer and return its ``contents`` list."""
    # Lazy imports so the module is importable without the SDK installed.
    from azure.ai.contentunderstanding import ContentUnderstandingClient
    from azure.core.credentials import AzureKeyCredential

    api_version = os.getenv("AZURE_CONTENT_UNDERSTANDING_API_VERSION")
    client = ContentUnderstandingClient(
        endpoint,
        AzureKeyCredential(key),
        **({"api_version": api_version} if api_version else {}),
    )
    poller = client.begin_analyze_binary(analyzer_id, pdf_bytes)
    result = poller.result()
    return result.contents or []


def run_azure_cu(pdf_path: str, page_num: int = 1) -> str:
    """Convert one PDF page to Markdown using Azure Content Understanding.

    Args:
        pdf_path: Local path to the PDF file.
        page_num: 1-indexed page to process (0 = whole document).

    Returns:
        Benchmark-ready Markdown for the page (empty string on no content).
    """
    endpoint = os.getenv("AZURE_CONTENT_UNDERSTANDING_ENDPOINT")
    key = os.getenv("AZURE_CONTENT_UNDERSTANDING_KEY")
    if not endpoint or not key:
        raise SystemExit(
            "You must set AZURE_CONTENT_UNDERSTANDING_ENDPOINT and "
            "AZURE_CONTENT_UNDERSTANDING_KEY"
        )

    # Extract the requested page to a temp single-page PDF (bench is per-page).
    temp_name = None
    if page_num and page_num > 0:
        reader = PdfReader(pdf_path)
        if page_num > len(reader.pages):
            raise ValueError(
                f"Page {page_num} does not exist in the PDF. PDF has {len(reader.pages)} pages."
            )
        writer = PdfWriter()
        writer.add_page(reader.pages[page_num - 1])
        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        tmp.close()
        temp_name = tmp.name
        with open(temp_name, "wb") as fh:
            writer.write(fh)
        pdf_to_process = temp_name
    else:
        pdf_to_process = pdf_path

    # Analyzer defaults to prebuilt-layout; override with AZURE_CU_ANALYZER_ID
    # (e.g. a custom analyzer with returnDetails=true so paragraph spans are returned).
    resolved_analyzer = os.getenv("AZURE_CU_ANALYZER_ID") or _ANALYZER_ID

    try:
        with open(pdf_to_process, "rb") as fh:
            data = fh.read()
        contents = _analyze_cu(data, endpoint, key, analyzer_id=resolved_analyzer)
        return _to_markdown(contents)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)
