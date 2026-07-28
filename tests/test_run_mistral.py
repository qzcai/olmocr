import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pypdf import PdfWriter

from olmocr.bench.runners.run_mistral import run_mistral


class RunMistralTest(unittest.TestCase):
    def test_separates_headers_and_footers_from_scored_markdown(self):
        process = Mock(
            return_value=SimpleNamespace(
                pages=[SimpleNamespace(markdown="body")]
            )
        )
        client = SimpleNamespace(ocr=SimpleNamespace(process=process))
        azure_client = types.ModuleType("mistralai.azure.client")
        azure_client.MistralAzure = Mock(return_value=client)

        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "page.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=72, height=72)
            with pdf_path.open("wb") as pdf:
                writer.write(pdf)

            with (
                patch.dict(
                    "os.environ",
                    {
                        "MISTRAL_API_KEY": "test-key",
                        "MISTRAL_OCR_PROVIDER": "azure",
                        "MISTRAL_API_ENDPOINT": "https://example.services.ai.azure.com",
                    },
                ),
                patch.dict(
                    sys.modules,
                    {"mistralai.azure.client": azure_client},
                ),
            ):
                result = run_mistral(str(pdf_path))

        self.assertEqual(result, "body")
        self.assertTrue(process.call_args.kwargs["extract_header"])
        self.assertTrue(process.call_args.kwargs["extract_footer"])
