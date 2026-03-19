"""
llm.py
------
Stage 2 of the pipeline: use Claude (claude-haiku) to extract structured
fields from OCR text. 

Why LLM over regex/rules?
- Handles OCR noise (e.g. "lnvoice" instead of "Invoice")
- Generalises across label variations ("Tax ID", "NIP", "VAT Reg No.")
- No hardcoded coordinates or brittle string patterns
- Returns null gracefully for missing fields
"""

import json
import os
import anthropic
from typing import Dict, Optional


# 9 required fields as per the assessment brief
REQUIRED_FIELDS = [
    "seller_name",
    "seller_tax_id",
    "client_name",
    "client_tax_id",
    "invoice_number",
    "invoice_date",
    "net_worth",
    "vat",
    "gross_worth",
]

EXTRACTION_PROMPT = """You are a precise invoice data extraction engine.

Given the raw OCR text extracted from an invoice image, extract the following 9 fields:

1. seller_name       — Name of the company/person issuing the invoice
2. seller_tax_id     — Tax ID / NIP / VAT registration number of the seller
3. client_name       — Name of the company/person being billed
4. client_tax_id     — Tax ID / NIP / VAT registration number of the client
5. invoice_number    — Invoice reference/number
6. invoice_date      — Date the invoice was issued (preserve original format)
7. net_worth         — Net amount before VAT (numeric value, preserve currency symbol if present)
8. vat               — VAT amount (numeric value, preserve currency symbol if present)
9. gross_worth       — Total gross amount including VAT

Rules:
- Return ONLY valid JSON, no markdown, no explanation, no preamble.
- If a field cannot be found or inferred, set its value to null.
- Do not invent or hallucinate values.
- For monetary fields, extract the numeric value as a string (e.g. "1234.56" or "1 234,56 PLN").
- For tax IDs, extract only the identifier string (e.g. "PL1234567890" or "123-456-78-90").

Output format (strict JSON):
{
  "seller_name": "...",
  "seller_tax_id": "...",
  "client_name": "...",
  "client_tax_id": "...",
  "invoice_number": "...",
  "invoice_date": "...",
  "net_worth": "...",
  "vat": "...",
  "gross_worth": "..."
}

OCR TEXT:
---------
{ocr_text}
---------
"""


def extract_fields(ocr_text: str, client: Optional[anthropic.Anthropic] = None) -> Dict[str, Optional[str]]:
    """
    Send OCR text to Claude claude-haiku-4-5 and parse the returned JSON.

    Args:
        ocr_text: Raw text extracted from invoice by OCR engine
        client: Optional pre-initialised Anthropic client (for reuse across calls)

    Returns:
        Dict with 9 fields; values are strings or None if not found
    """
    if client is None:
        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    prompt = EXTRACTION_PROMPT.replace("{ocr_text}", ocr_text)

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = message.content[0].text.strip()

    # Strip markdown fences if model adds them despite instructions
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: return nulls rather than crash the pipeline
        print(f"    [WARN] JSON parse failed. Raw response: {raw[:200]}")
        data = {}

    # Ensure all 9 fields are present (fill missing with None)
    return {field: data.get(field) for field in REQUIRED_FIELDS}


def batch_extract(ocr_results: list) -> list:
    """
    Run LLM extraction over a list of (filename, ocr_text) tuples.
    Reuses a single Anthropic client for efficiency.

    Returns list of dicts: {filename, seller_name, ..., gross_worth}
    """
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    records = []

    for idx, (filename, ocr_text) in enumerate(ocr_results, 1):
        print(f"  LLM [{idx}/{len(ocr_results)}]: {filename}")

        if not ocr_text.strip():
            print(f"    [WARN] Empty OCR text for {filename}, skipping LLM call.")
            fields = {field: None for field in REQUIRED_FIELDS}
        else:
            fields = extract_fields(ocr_text, client=client)

        record = {"filename": filename, **fields}
        records.append(record)

    return records
