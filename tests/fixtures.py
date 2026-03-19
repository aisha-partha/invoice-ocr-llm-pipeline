"""
fixtures.py
-----------
Synthetic OCR text samples and expected extraction outputs.

These are NOT pulled from the actual Kaggle dataset — they are hand-crafted
to cover edge cases that real invoice data will surface.

Each fixture is a dict with:
  - 'description': what scenario this tests
  - 'ocr_text':    simulated OCR output (with realistic noise)
  - 'expected':    ground truth field values (None = field not present)
"""

# ── Fixture 1: Clean, well-structured invoice ──────────────────────────────
CLEAN_INVOICE = {
    "description": "Clean invoice — all 9 fields present, no OCR noise",
    "ocr_text": """
INVOICE
Invoice No: INV-2024-00331
Date: 15/01/2024

Seller:
TechSupply Sp. z o.o.
ul. Warszawska 12, 00-001 Warsaw
NIP: PL1234567890

Bill To:
RetailCorp S.A.
ul. Krakowska 5, 30-001 Krakow
NIP: PL0987654321

Description          Net         VAT 23%     Gross
Software License     10,000.00   2,300.00    12,300.00

TOTAL NET:   10,000.00 PLN
TOTAL VAT:    2,300.00 PLN
TOTAL GROSS: 12,300.00 PLN
""",
    "expected": {
        "seller_name": "TechSupply Sp. z o.o.",
        "seller_tax_id": "PL1234567890",
        "client_name": "RetailCorp S.A.",
        "client_tax_id": "PL0987654321",
        "invoice_number": "INV-2024-00331",
        "invoice_date": "15/01/2024",
        "net_worth": "10,000.00 PLN",
        "vat": "2,300.00 PLN",
        "gross_worth": "12,300.00 PLN",
    },
}

# ── Fixture 2: OCR noise — common character substitutions ──────────────────
NOISY_OCR_INVOICE = {
    "description": "OCR noise — 0/O confusion, l/1 substitution, fragmented lines",
    "ocr_text": """
lNV0lCE
lnvoice N0: lNV-2024-00332
Date: 16/O1/2O24

Se1ler:
A1phaTech S.A.
NlP: PL12345б789O

Bi11 To:
BetaCorp Sp. z o.o.
NlP: PLO98765432l

T0TAL NET:   5,OOO.OO PLN
T0TAL VAT:   1,15O.OO PLN
T0TAL GR0SS:  6,15O.OO PLN
""",
    "expected": {
        # LLM should recover these despite OCR noise
        "seller_name": "AlphaTech S.A.",
        "seller_tax_id": None,  # Too garbled — acceptable null
        "client_name": "BetaCorp Sp. z o.o.",
        "client_tax_id": None,  # Too garbled — acceptable null
        "invoice_number": "INV-2024-00332",
        "invoice_date": "16/01/2024",
        "net_worth": "5,000.00 PLN",
        "vat": "1,150.00 PLN",
        "gross_worth": "6,150.00 PLN",
    },
}

# ── Fixture 3: Missing fields — partial invoice ────────────────────────────
PARTIAL_INVOICE = {
    "description": "Missing client tax ID and VAT line — fields should be null, not hallucinated",
    "ocr_text": """
FAKTURA VAT
Nr: FV/2024/001
Data: 20.01.2024

Sprzedawca:
GammaSoft Sp. z o.o.
NIP: 5261234567

Nabywca:
DeltaRetail Sp. z o.o.
ul. Poznanska 3, Poznan

Wartosc netto:    8,500.00 zl
Wartosc brutto:   10,455.00 zl
""",
    "expected": {
        "seller_name": "GammaSoft Sp. z o.o.",
        "seller_tax_id": "5261234567",
        "client_name": "DeltaRetail Sp. z o.o.",
        "client_tax_id": None,   # Not present — must be null
        "invoice_number": "FV/2024/001",
        "invoice_date": "20.01.2024",
        "net_worth": "8,500.00 zl",
        "vat": None,              # Not explicitly listed — must be null
        "gross_worth": "10,455.00 zl",
    },
}

# ── Fixture 4: Non-standard label variants ─────────────────────────────────
LABEL_VARIANTS_INVOICE = {
    "description": "Non-standard field labels — 'Tax Reg No', 'Document No', 'Amount Due'",
    "ocr_text": """
TAX INVOICE
Document No: DOC-331-2024
Issue Date: 22 January 2024

From:
Epsilon Services Ltd
Tax Reg No: GB123456789

To:
Zeta Holdings PLC
VAT Number: GB987654321

Subtotal (excl. VAT):  GBP 3,200.00
VAT @ 20%:             GBP   640.00
Amount Due:            GBP 3,840.00
""",
    "expected": {
        "seller_name": "Epsilon Services Ltd",
        "seller_tax_id": "GB123456789",
        "client_name": "Zeta Holdings PLC",
        "client_tax_id": "GB987654321",
        "invoice_number": "DOC-331-2024",
        "invoice_date": "22 January 2024",
        "net_worth": "GBP 3,200.00",
        "vat": "GBP 640.00",
        "gross_worth": "GBP 3,840.00",
    },
}

# ── Fixture 5: Empty OCR output ────────────────────────────────────────────
EMPTY_OCR = {
    "description": "Empty OCR text — all fields must be null, no crash",
    "ocr_text": "",
    "expected": {field: None for field in [
        "seller_name", "seller_tax_id", "client_name", "client_tax_id",
        "invoice_number", "invoice_date", "net_worth", "vat", "gross_worth",
    ]},
}

# ── Fixture 6: Numbers-heavy OCR — monetary parsing ───────────────────────
MULTI_VAT_INVOICE = {
    "description": "Multiple VAT rates on one invoice — should extract totals row only",
    "ocr_text": """
INVOICE No: INV-2024-00381
Date: 31/01/2024

Seller: OmegaTech S.A.  NIP: PL1111111111
Client: SigmaRetail Sp. z o.o.  NIP: PL2222222222

Item 1 (VAT 8%):   Net 1,000.00  VAT 80.00   Gross 1,080.00
Item 2 (VAT 23%):  Net 2,000.00  VAT 460.00  Gross 2,460.00

TOTAL NET:    3,000.00 PLN
TOTAL VAT:      540.00 PLN
TOTAL GROSS:  3,540.00 PLN
""",
    "expected": {
        "seller_name": "OmegaTech S.A.",
        "seller_tax_id": "PL1111111111",
        "client_name": "SigmaRetail Sp. z o.o.",
        "client_tax_id": "PL2222222222",
        "invoice_number": "INV-2024-00381",
        "invoice_date": "31/01/2024",
        "net_worth": "3,000.00 PLN",
        "vat": "540.00 PLN",
        "gross_worth": "3,540.00 PLN",
    },
}

ALL_FIXTURES = [
    CLEAN_INVOICE,
    NOISY_OCR_INVOICE,
    PARTIAL_INVOICE,
    LABEL_VARIANTS_INVOICE,
    EMPTY_OCR,
    MULTI_VAT_INVOICE,
]
