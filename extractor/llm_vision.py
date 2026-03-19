"""
llm_vision.py
-------------
Alternative to the OCR + LLM hybrid: send the invoice image DIRECTLY
to Claude's vision API and extract fields in a single step.

Tradeoffs vs hybrid approach:
  Pros:
    - No OCR errors propagated to extraction step
    - Fewer moving parts (no EasyOCR dependency)
    - Handles rotated / skewed images better
    - Single API call per invoice
  Cons:
    - Higher token cost (image tokens vs text tokens)
    - Slower on large batches (image encoding overhead)
    - Less interpretable — no intermediate OCR text to debug
    - Requires images to be under ~5MB

Use this module for comparison experiments or when OCR quality is poor.
"""

import base64
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import anthropic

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

VISION_PROMPT = """You are a precise invoice data extraction engine. Examine this invoice image carefully.

Extract the following 9 fields:

1. seller_name       — Name of the company/person issuing the invoice
2. seller_tax_id     — Tax ID / NIP / VAT registration number of the seller
3. client_name       — Name of the company/person being billed
4. client_tax_id     — Tax ID / NIP / VAT registration number of the client
5. invoice_number    — Invoice reference/number
6. invoice_date      — Date the invoice was issued (preserve original format)
7. net_worth         — Net amount before VAT (preserve currency symbol if present)
8. vat               — VAT amount (preserve currency symbol if present)
9. gross_worth       — Total gross amount including VAT

Rules:
- Return ONLY valid JSON, no markdown, no explanation, no preamble.
- If a field cannot be found or confidently read, set its value to null.
- Do not invent or hallucinate values.
- For monetary fields, extract as string preserving original formatting.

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
}"""


def _encode_image(image_path: str) -> Tuple[str, str]:
    """
    Base64-encode an image file and detect its media type.
    Returns (base64_data, media_type).
    """
    suffix = Path(image_path).suffix.lower()
    media_type_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    media_type = media_type_map.get(suffix, "image/jpeg")

    with open(image_path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")

    return data, media_type


def extract_fields(image_path: str, client: Optional[anthropic.Anthropic] = None) -> Dict[str, Optional[str]]:
    """
    Extract invoice fields by sending the image directly to Claude vision.

    Args:
        image_path: Path to invoice image file
        client: Optional pre-initialised Anthropic client

    Returns:
        Dict with 9 fields; values are strings or None if not found
    """
    if client is None:
        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    image_data, media_type = _encode_image(image_path)

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_data,
                        },
                    },
                    {"type": "text", "text": VISION_PROMPT},
                ],
            }
        ],
    )

    raw = message.content[0].text.strip()

    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        print(f"    [WARN] JSON parse failed for {image_path}. Raw: {raw[:200]}")
        data = {}

    return {field: data.get(field) for field in REQUIRED_FIELDS}


def batch_extract(image_dir: str, extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> List[dict]:
    """
    Run vision extraction over all images in a directory.

    Returns list of dicts: {filename, seller_name, ..., gross_worth}
    """
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    images = sorted([p for p in Path(image_dir).iterdir() if p.suffix.lower() in extensions])

    if not images:
        raise FileNotFoundError(f"No images found in {image_dir}")

    print(f"Found {len(images)} images. Running vision extraction...")
    records = []

    for idx, img_path in enumerate(images, 1):
        print(f"  Vision [{idx}/{len(images)}]: {img_path.name}")
        fields = extract_fields(str(img_path), client=client)
        records.append({"filename": img_path.name, **fields})

    return records
