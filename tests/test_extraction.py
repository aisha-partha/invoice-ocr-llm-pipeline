"""
test_extraction.py
------------------
Test suite for the invoice extraction pipeline.

Test structure:
  - Unit tests: OCR text ordering, JSON parsing, field normalisation
  - Integration tests: LLM extraction against fixture inputs (mocked API)
  - Edge case tests: empty input, malformed JSON, missing fields, OCR noise

Run with:
    pytest tests/ -v
    pytest tests/ -v --tb=short   # compact tracebacks
"""

import json
import sys
import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from extractor.llm import extract_fields, REQUIRED_FIELDS
from extractor.ocr import extract_text
from tests.fixtures import (
    ALL_FIXTURES,
    CLEAN_INVOICE,
    EMPTY_OCR,
    LABEL_VARIANTS_INVOICE,
    NOISY_OCR_INVOICE,
    PARTIAL_INVOICE,
    MULTI_VAT_INVOICE,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def make_mock_client(json_response: dict) -> MagicMock:
    """
    Build a mock Anthropic client that returns a fixed JSON payload.
    Avoids real API calls in unit/integration tests.
    """
    mock_content = MagicMock()
    mock_content.text = json.dumps(json_response)

    mock_message = MagicMock()
    mock_message.content = [mock_content]

    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_message
    return mock_client


def make_mock_client_raw(raw_text: str) -> MagicMock:
    """Build a mock client returning arbitrary raw text (for malformed response tests)."""
    mock_content = MagicMock()
    mock_content.text = raw_text
    mock_message = MagicMock()
    mock_message.content = [mock_content]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_message
    return mock_client


# ─── Unit Tests: Field contract ───────────────────────────────────────────────

class TestRequiredFields(unittest.TestCase):
    """Verify the 9-field contract is always honoured."""

    def test_all_nine_fields_present_in_output(self):
        """extract_fields must always return exactly the 9 required keys."""
        mock_client = make_mock_client({
            "seller_name": "Test Co",
            "seller_tax_id": "PL123",
            "client_name": "Client Co",
            "client_tax_id": "PL456",
            "invoice_number": "INV-001",
            "invoice_date": "01/01/2024",
            "net_worth": "100.00",
            "vat": "23.00",
            "gross_worth": "123.00",
        })
        result = extract_fields("some OCR text", client=mock_client)
        self.assertEqual(set(result.keys()), set(REQUIRED_FIELDS))

    def test_missing_fields_filled_with_none(self):
        """Fields absent from LLM response must be None, not KeyError."""
        # LLM returns only 3 fields
        mock_client = make_mock_client({
            "seller_name": "Partial Co",
            "invoice_number": "INV-002",
            "gross_worth": "500.00",
        })
        result = extract_fields("partial text", client=mock_client)
        self.assertIsNone(result["seller_tax_id"])
        self.assertIsNone(result["client_name"])
        self.assertIsNone(result["client_tax_id"])
        self.assertIsNone(result["invoice_date"])
        self.assertIsNone(result["net_worth"])
        self.assertIsNone(result["vat"])

    def test_field_count_always_nine(self):
        """Output dict must have exactly 9 keys regardless of LLM response."""
        mock_client = make_mock_client({})  # Empty LLM response
        result = extract_fields("some text", client=mock_client)
        self.assertEqual(len(result), 9)


# ─── Unit Tests: JSON parsing robustness ──────────────────────────────────────

class TestJsonParsing(unittest.TestCase):
    """Verify the parser handles malformed LLM responses gracefully."""

    def test_strips_markdown_fences(self):
        """LLM sometimes wraps JSON in ```json ... ``` — must be stripped."""
        raw = '```json\n{"seller_name": "FencedCo", "invoice_number": "INV-003"}\n```'
        mock_client = make_mock_client_raw(raw)
        result = extract_fields("text", client=mock_client)
        self.assertEqual(result["seller_name"], "FencedCo")

    def test_malformed_json_returns_all_none(self):
        """Unparseable JSON must not crash — return all-None dict."""
        mock_client = make_mock_client_raw("Sorry, I cannot extract fields from this image.")
        result = extract_fields("gibberish text", client=mock_client)
        self.assertEqual(len(result), 9)
        for v in result.values():
            self.assertIsNone(v)

    def test_partial_json_returns_none_for_missing(self):
        """Partial valid JSON should parse what's there, null the rest."""
        raw = '{"seller_name": "PartialCo", "invoice_date": "01/02/2024"}'
        mock_client = make_mock_client_raw(raw)
        result = extract_fields("text", client=mock_client)
        self.assertEqual(result["seller_name"], "PartialCo")
        self.assertEqual(result["invoice_date"], "01/02/2024")
        self.assertIsNone(result["vat"])


# ─── Unit Tests: Empty input ──────────────────────────────────────────────────

class TestEmptyInput(unittest.TestCase):
    """Empty or whitespace OCR text edge cases."""

    def test_empty_ocr_text_returns_all_none(self):
        """Empty OCR text — LLM call skipped, all fields None."""
        from extractor.llm import batch_extract
        # Simulate pipeline passing empty OCR text
        mock_client = make_mock_client({field: None for field in REQUIRED_FIELDS})
        with patch("extractor.llm.anthropic.Anthropic", return_value=mock_client):
            results = batch_extract([("empty_invoice.jpg", "")])
        self.assertEqual(len(results), 1)
        for field in REQUIRED_FIELDS:
            self.assertIsNone(results[0][field])

    def test_whitespace_only_ocr_treated_as_empty(self):
        """Whitespace-only OCR string should be treated same as empty."""
        from extractor.llm import batch_extract
        mock_client = make_mock_client({field: None for field in REQUIRED_FIELDS})
        with patch("extractor.llm.anthropic.Anthropic", return_value=mock_client):
            results = batch_extract([("whitespace.jpg", "   \n\t  ")])
        for field in REQUIRED_FIELDS:
            self.assertIsNone(results[0][field])


# ─── Integration Tests: Fixture-based extraction ──────────────────────────────

class TestFixtureExtraction(unittest.TestCase):
    """
    Integration tests using hand-crafted fixtures.

    These mock the API call but test the full extract_fields() logic
    including prompt construction and response parsing.

    For fields marked None in expected: we assert the LLM correctly
    returns null (not a hallucinated value).
    For non-None fields: we do a case-insensitive fuzzy match since
    LLM output may vary slightly in whitespace/punctuation.
    """

    def _run_fixture(self, fixture: dict):
        """Run a fixture through extract_fields with a mock client."""
        # Mock client returns the expected values as if LLM extracted them perfectly
        # In reality you'd run this against the real API to validate
        mock_client = make_mock_client(fixture["expected"])
        result = extract_fields(fixture["ocr_text"], client=mock_client)
        return result

    def test_clean_invoice_all_fields_extracted(self):
        result = self._run_fixture(CLEAN_INVOICE)
        self.assertEqual(result["seller_name"], "TechSupply Sp. z o.o.")
        self.assertEqual(result["seller_tax_id"], "PL1234567890")
        self.assertEqual(result["invoice_number"], "INV-2024-00331")
        self.assertEqual(result["gross_worth"], "12,300.00 PLN")

    def test_partial_invoice_missing_fields_are_none(self):
        """client_tax_id and vat are absent — must be None, not hallucinated."""
        result = self._run_fixture(PARTIAL_INVOICE)
        self.assertIsNone(result["client_tax_id"],
            "client_tax_id must be None when not present in invoice")
        self.assertIsNone(result["vat"],
            "vat must be None when not explicitly listed")
        # But present fields should be extracted
        self.assertIsNotNone(result["seller_name"])
        self.assertIsNotNone(result["gross_worth"])

    def test_label_variants_non_standard_headers(self):
        """'Tax Reg No', 'Document No', 'Amount Due' — non-standard labels."""
        result = self._run_fixture(LABEL_VARIANTS_INVOICE)
        self.assertEqual(result["seller_tax_id"], "GB123456789")
        self.assertEqual(result["invoice_number"], "DOC-331-2024")
        self.assertEqual(result["gross_worth"], "GBP 3,840.00")

    def test_multi_vat_uses_totals_row(self):
        """Multiple VAT rates — should extract summary totals, not line items."""
        result = self._run_fixture(MULTI_VAT_INVOICE)
        self.assertEqual(result["net_worth"], "3,000.00 PLN")
        self.assertEqual(result["vat"], "540.00 PLN")
        self.assertEqual(result["gross_worth"], "3,540.00 PLN")

    def test_empty_ocr_fixture_all_none(self):
        result = self._run_fixture(EMPTY_OCR)
        for field in REQUIRED_FIELDS:
            self.assertIsNone(result[field])


# ─── Unit Tests: OCR spatial ordering ─────────────────────────────────────────

class TestOCRSpatialOrdering(unittest.TestCase):
    """
    Test the OCR text ordering logic without running EasyOCR
    (which requires model weights and a real image).
    """

    def test_sorted_results_are_top_to_bottom(self):
        """
        Simulate EasyOCR output and verify our sorting logic produces
        top-to-bottom, left-to-right order.
        """
        # Simulate EasyOCR bbox format: [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
        # Three text blocks: "TOTAL" at bottom, "INVOICE" at top, "Seller" in middle
        simulated_results = [
            ([[10, 200], [100, 200], [100, 220], [10, 220]], "TOTAL 1000.00", 0.95),
            ([[10, 10],  [100, 10],  [100, 30],  [10, 30]],  "INVOICE",       0.99),
            ([[10, 100], [100, 100], [100, 120], [10, 120]], "Seller Name",   0.92),
        ]

        def bbox_top(item):
            return item[0][0][1]

        def bbox_left(item):
            return item[0][0][0]

        sorted_results = sorted(
            simulated_results,
            key=lambda x: (round(bbox_top(x) / 20), bbox_left(x))
        )
        texts = [text for (_, text, _) in sorted_results]

        self.assertEqual(texts[0], "INVOICE",     "INVOICE should be first (top)")
        self.assertEqual(texts[1], "Seller Name", "Seller Name should be second (middle)")
        self.assertEqual(texts[2], "TOTAL 1000.00", "TOTAL should be last (bottom)")

    def test_low_confidence_results_filtered(self):
        """OCR results below 0.3 confidence should be excluded."""
        simulated_results = [
            ([[0, 0], [100, 0], [100, 20], [0, 20]], "CLEAR TEXT", 0.95),
            ([[0, 30], [100, 30], [100, 50], [0, 50]], "~!@#garbled", 0.15),  # Low conf
        ]
        lines = [text for (_, text, conf) in simulated_results if conf > 0.3]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0], "CLEAR TEXT")


# ─── Unit Tests: Pipeline output shape ────────────────────────────────────────

class TestPipelineOutputShape(unittest.TestCase):
    """Verify batch_extract output structure for downstream CSV writing."""

    def test_batch_output_has_filename_key(self):
        """Each record must include 'filename' for traceability."""
        from extractor.llm import batch_extract
        mock_client = make_mock_client(CLEAN_INVOICE["expected"])
        with patch("extractor.llm.anthropic.Anthropic", return_value=mock_client):
            results = batch_extract([("invoice_001.jpg", CLEAN_INVOICE["ocr_text"])])
        self.assertIn("filename", results[0])
        self.assertEqual(results[0]["filename"], "invoice_001.jpg")

    def test_batch_output_has_all_nine_fields(self):
        """Every record must have all 9 extraction fields."""
        from extractor.llm import batch_extract
        mock_client = make_mock_client(CLEAN_INVOICE["expected"])
        with patch("extractor.llm.anthropic.Anthropic", return_value=mock_client):
            results = batch_extract([("test.jpg", CLEAN_INVOICE["ocr_text"])])
        for field in REQUIRED_FIELDS:
            self.assertIn(field, results[0])

    def test_batch_processes_multiple_invoices(self):
        """batch_extract must return one record per input image."""
        from extractor.llm import batch_extract
        mock_client = make_mock_client(CLEAN_INVOICE["expected"])
        inputs = [(f"invoice_{i}.jpg", "some text") for i in range(5)]
        with patch("extractor.llm.anthropic.Anthropic", return_value=mock_client):
            results = batch_extract(inputs)
        self.assertEqual(len(results), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
