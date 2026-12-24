import base64
from contextlib import closing
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from PIL import Image
import pypdfium2 as pdfium

from olmocr.bench.runners import run_cohere as cohere_module
from olmocr.bench.runners.run_cohere import (
    _EntraTokenProvider,
    _parse_image_data_uri,
    _render_pdf_page_to_data_uri,
    _validate_endpoint,
    run_cohere,
)


def _write_pdf(path: Path, width_pt: float = 612.0, height_pt: float = 792.0) -> Path:
    with closing(pdfium.PdfDocument.new()) as doc:
        page = doc.new_page(width_pt, height_pt)
        page.close()
        doc.save(path)
    return path


class RunCohereTests(unittest.TestCase):
    def test_validate_endpoint_requires_https(self):
        self.assertEqual(
            _validate_endpoint("https://example.test/v2/parse"),
            "https://example.test/v2/parse",
        )
        for bad in ("http://example.test/v2/parse", "not-a-url", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _validate_endpoint(bad)

    def test_render_pdf_page_standard_uses_png_at_150_dpi(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = _write_pdf(Path(directory) / "letter.pdf", 612.0, 792.0)
            uri = _render_pdf_page_to_data_uri(str(pdf_path), page_num=1)

        self.assertTrue(uri.startswith("data:image/png;base64,"))
        raw = base64.b64decode(uri.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as image:
            self.assertAlmostEqual(image.width, 1275, delta=1)
            self.assertAlmostEqual(image.height, 1650, delta=1)

    def test_render_pdf_page_caps_oversized_pages_to_max_pixels_as_jpeg(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = _write_pdf(Path(directory) / "huge.pdf", 4800.0, 3000.0)
            uri = _render_pdf_page_to_data_uri(
                str(pdf_path),
                page_num=1,
                dpi=150.0,
                max_pixels=1_000_000,
            )

        self.assertTrue(uri.startswith("data:image/jpeg;base64,"))
        raw = base64.b64decode(uri.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as image:
            self.assertLessEqual(image.width * image.height, 1_000_000)
            self.assertGreater(image.width * image.height, 900_000)

    def test_render_pdf_page_rejects_out_of_range_page(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = _write_pdf(Path(directory) / "single.pdf")
            with self.assertRaises(ValueError):
                _render_pdf_page_to_data_uri(str(pdf_path), page_num=2)
            with self.assertRaises(ValueError):
                _render_pdf_page_to_data_uri(str(pdf_path), page_num=0)

    def test_parse_image_retries_429_and_extracts_markdown(self):
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            self.assertEqual(request.headers["authorization"], "Bearer tok-1")
            self.assertEqual(request.headers["azureml-model-group"], "group-a")
            if calls == 1:
                return httpx.Response(429, headers={"retry-after": "0.01"}, text="rate limited")
            return httpx.Response(
                200,
                json={"pages": [{"markdown": {"content": "# Parsed Title\n\nBody"}}]},
            )

        provider = Mock(spec=_EntraTokenProvider)
        provider.get_token.return_value = "tok-1"
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            with patch("olmocr.bench.runners.run_cohere.time.sleep"):
                markdown = _parse_image_data_uri(
                    "data:image/png;base64,AAAA",
                    endpoint="https://example.test/v2/parse",
                    model_group="group-a",
                    token_provider=provider,
                    client=client,
                )

        self.assertEqual(calls, 2)
        self.assertEqual(markdown, "# Parsed Title\n\nBody")

    def test_entra_token_provider_caches_and_excludes_vm_mi(self):
        fake_cred = Mock()
        fake_cred.get_token.return_value = SimpleNamespace(token="abc", expires_on=9999999999.0)
        with patch("olmocr.bench.runners.run_cohere._build_credential", return_value=fake_cred) as factory:
            provider = _EntraTokenProvider("default")
            self.assertEqual(provider.get_token(), "abc")
            self.assertEqual(provider.get_token(), "abc")
        factory.assert_called_once_with("default")
        fake_cred.get_token.assert_called_once_with("https://ml.azure.com/.default")

    def test_run_cohere_end_to_end_and_missing_env(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = _write_pdf(Path(directory) / "page.pdf")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(SystemExit):
                    run_cohere(str(pdf_path))

            fake_provider = Mock(spec=_EntraTokenProvider)
            fake_provider.get_token.return_value = "tok"
            with (
                patch.dict(
                    os.environ,
                    {
                        "COHERE_API_ENDPOINT": "https://example.test/v2/parse",
                        "COHERE_MODEL_GROUP": "group-x",
                        "COHERE_AUTH_MODE": "azure_cli",
                    },
                    clear=True,
                ),
                patch.object(cohere_module, "_get_token_provider", return_value=fake_provider),
                patch.object(cohere_module, "_parse_image_data_uri", return_value="ok-md") as parse_mock,
            ):
                result = run_cohere(str(pdf_path), page_num=1)

        self.assertEqual(result, "ok-md")
        self.assertEqual(parse_mock.call_args.kwargs["endpoint"], "https://example.test/v2/parse")
        self.assertEqual(parse_mock.call_args.kwargs["model_group"], "group-x")


if __name__ == "__main__":
    unittest.main()
