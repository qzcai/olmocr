"""olmOCR-Bench runner for Azure AI Document Intelligence (prebuilt-layout).

Returns GitHub-flavored Markdown for a single PDF page, which is what
olmOCR-Bench scores. DI's prebuilt-layout model emits Markdown natively
(outputContentFormat="markdown"): headings, reading-order text, and HTML
``<table>`` blocks.

Raw DI Markdown is adapted to what the benchmark scores by ``di_result_to_markdown``,
which uses the structured result (paragraph spans + roles) to drop page
headers/footers/numbers and reflow each paragraph; see that function for detail.

Auth (env): AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT, AZURE_DOCUMENT_INTELLIGENCE_KEY.

Usage from the bench harness:
    python -m olmocr.bench.convert azure_di --dir ./olmOCR-bench/bench_data
"""

from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING

from pypdf import PdfReader, PdfWriter

if TYPE_CHECKING:
    from azure.ai.documentintelligence.models import AnalyzeResult

# --- Post-processing: adapt raw DI Markdown to what the bench scores. ---------
#
# The DI ``AnalyzeResult`` tells us where every paragraph is and what role it
# plays. Rather than rebuild the Markdown (which would drop tables and other
# non-paragraph content), we keep it verbatim and only compute a list of edits:
# remove page header/footer/number spans and join wrapped lines within
# paragraphs (dropping word-splitting hyphens). DI OCRs text
# faithfully (it keeps end-of-line hyphens: "nu-\nclear"), so the hyphen fix is
# applied per paragraph.


def _to_markdown(result: "AnalyzeResult") -> str:
    """Build benchmark-ready Markdown from a DI layout (markdown) result.

    Keep DI's Markdown verbatim and only compute one edit
    ``(start, end, replacement)`` per paragraph, so non-paragraph content
    (tables, etc.) between the spans survives untouched. A page
    header/footer/number paragraph is replaced with "" (removed); every other
    paragraph is replaced with its wrapped lines joined onto one line (dropping a
    word-splitting hyphen).
    """
    content = result.content or ""
    _DROP_ROLES = {"pageHeader", "pageFooter", "pageNumber"}

    def is_hyphen(ch: str) -> bool:
        """True for a hyphen or soft hyphen: a candidate end-of-line word split."""
        return ch in "-\u00ad"

    edits = []  # (start, end, replacement)
    for paragraph in result.paragraphs or []:
        if not paragraph.spans:
            continue
        span = paragraph.spans[0]
        start, end = span.offset, span.offset + span.length

        if paragraph.role in _DROP_ROLES:
            edits.append((start, end, ""))  # remove page boilerplate
            continue

        # Join the paragraph's wrapped lines onto one line.
        lines = [ln.strip() for ln in content[start:end].splitlines() if ln.strip()]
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

    # Concatenate the untouched gaps and the edited spans in order (O(n)).
    out, pos = [], 0
    for start, end, replacement in sorted(edits):
        out.append(content[pos:start])
        out.append(replacement)
        pos = end
    out.append(content[pos:])
    return "".join(out).strip()


def run_azure_di(pdf_path: str, page_num: int = 1) -> str:
    """Convert one PDF page to Markdown using Azure Document Intelligence.

    Args:
        pdf_path: Local path to the PDF file.
        page_num: 1-indexed page to process (0 = whole document).

    Returns:
        Benchmark-ready Markdown for the page (empty string on no content).
    """
    endpoint = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
    key = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY")
    if not endpoint or not key:
        raise SystemExit(
            "You must set AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT and "
            "AZURE_DOCUMENT_INTELLIGENCE_KEY"
        )

    # Lazy imports so the module is importable without the SDK installed.
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.ai.documentintelligence.models import (
        AnalyzeDocumentRequest,
        DocumentContentFormat,
    )
    from azure.core.credentials import AzureKeyCredential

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

    try:
        client = DocumentIntelligenceClient(endpoint=endpoint, credential=AzureKeyCredential(key))
        with open(pdf_to_process, "rb") as fh:
            data = fh.read()
        poller = client.begin_analyze_document(
            "prebuilt-layout",
            AnalyzeDocumentRequest(bytes_source=data),
            output_content_format=DocumentContentFormat.MARKDOWN,
        )
        result = poller.result()
        return _to_markdown(result)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)
