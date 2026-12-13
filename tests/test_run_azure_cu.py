import os
import unittest
from unittest.mock import Mock, patch

from olmocr.bench.runners.run_azure_cu import _analyze_cu


class AzureCuApiVersionTests(unittest.TestCase):
    def test_api_version_is_forwarded_only_when_configured(self):
        for version in (None, "2026-01-01-preview"):
            with (
                self.subTest(version=version),
                patch.dict(os.environ, {}, clear=True),
                patch("azure.ai.contentunderstanding.ContentUnderstandingClient") as factory,
            ):
                if version is not None:
                    os.environ["AZURE_CONTENT_UNDERSTANDING_API_VERSION"] = version
                result = Mock(contents=["content"])
                factory.return_value.begin_analyze_binary.return_value.result.return_value = result
                self.assertEqual(_analyze_cu(b"pdf", "https://example.test", "key"), ["content"])
                self.assertEqual(
                    factory.call_args.kwargs,
                    {"api_version": version} if version is not None else {},
                )
                factory.return_value.begin_analyze_binary.assert_called_once_with("prebuilt-layout", b"pdf")
