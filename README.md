# Invoice Field Extractor — Hybrid OCR + LLM Pipeline

A Python solution that extracts 9 key fields from fixed-layout invoice images using a two-stage hybrid approach: **EasyOCR** for text extraction and **Claude claude-haiku-4-5** (via Anthropic API) for semantic field extraction.

---

## Architecture

```
[Invoice Images]
      │
      ▼
┌──────────────────────┐
│   Stage 1: EasyOCR   │  ← Spatially-ordered text extraction
│   Image → Raw Text   │    Bounding boxes sorted top→bottom, left→right
└──────────────────────┘
      │
      ▼  (layout-preserved plain text)
┌──────────────────────────────┐
│  Stage 2: Claude claude-haiku-4-5   │  ← Semantic field extraction
│  Raw Text → Structured JSON  │    Strict JSON prompt, null on missing fields
└──────────────────────────────┘
      │
      ▼
┌──────────────┐
│  output.csv  │  ← pandas, one row per invoice
└──────────────┘
```

---

## Design Decisions

### Why EasyOCR over Tesseract?
- Better out-of-the-box accuracy on real-world invoice fonts
- Returns bounding boxes natively (used for spatial ordering)
- No system-level dependencies — pure Python install

### Why LLM for field extraction?
The brief specifically says *"avoid hardcoding pixel coordinates"* and the solution must *"generalise within the template family"*. An LLM-based approach achieves this because:

- It understands **label semantics** — handles variations like "Tax ID", "NIP", "VAT Reg No.", "Taxpayer ID" without separate rules
- It is **robust to OCR noise** — recovers from garbled characters that would break regex
- It **gracefully returns null** for missing fields rather than crashing
- It requires **zero per-template configuration** — the same prompt works across layout variants

### Why Claude claude-haiku-4-5?
- Fast (sub-second per invoice for this payload size)
- Cost-efficient for batch processing
- Strict instruction-following — reliably returns valid JSON

### Spatial ordering in OCR
Rather than dumping raw OCR output, the text blocks are sorted by vertical position (with a ±20px band tolerance) then horizontally within each band. This preserves the invoice's **label → value** spatial relationship, giving the LLM positional context without any hardcoded coordinates.

---

## Project Structure

```
invoice-extractor/
├── images/                  # Place the 50 invoice images here
├── extractor/
│   ├── __init__.py
│   ├── ocr.py               # EasyOCR wrapper with spatial ordering
│   ├── llm.py               # Claude API extraction with JSON prompt
│   └── pipeline.py          # Orchestrates both stages
├── main.py                  # Entry point — runs pipeline, writes CSV
├── output.csv               # Final deliverable (generated after run)
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### 1. Prerequisites
- Python 3.9+
- An Anthropic API key ([get one here](https://console.anthropic.com/))

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add invoice images
Place the 50 invoice images (`batch1-0331` to `batch1-0381`) into the `images/` directory.

### 4. Set your API key
```bash
export ANTHROPIC_API_KEY=your_api_key_here
```

### 5. Run
```bash
python main.py --images ./images --output output.csv
```

**Optional arguments:**
| Argument | Default | Description |
|---|---|---|
| `--images` | `./images` | Path to invoice image folder |
| `--output` | `output.csv` | Output CSV file path |

---

## Output Format

`output.csv` contains one row per invoice with these columns:

| Column | Description |
|---|---|
| `filename` | Source image filename |
| `seller_name` | Name of the invoicing entity |
| `seller_tax_id` | Seller's tax / VAT registration number |
| `client_name` | Name of the billed entity |
| `client_tax_id` | Client's tax / VAT registration number |
| `invoice_number` | Invoice reference number |
| `invoice_date` | Invoice issue date |
| `net_worth` | Net amount before VAT |
| `vat` | VAT amount |
| `gross_worth` | Total gross amount including VAT |

Fields not found in an invoice are recorded as empty (null) rather than guessed.

---

## Extending the Solution

- **Parallel processing**: The `batch_extract` functions can be wrapped with `concurrent.futures.ThreadPoolExecutor` for faster throughput on larger batches
- **Different LLM providers**: The `llm.py` module can be swapped to use OpenAI, Gemini, or a local model — only the client initialisation changes
- **Confidence scoring**: EasyOCR confidence scores are already captured; these can be surfaced in the output CSV as a quality signal
- **Alternative OCR**: The `ocr.py` module can be replaced with AWS Textract or Azure Document Intelligence for production-grade accuracy with zero model management

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `easyocr` | 1.7.1 | OCR engine |
| `anthropic` | ≥0.30.0 | Claude API client |
| `pandas` | ≥2.0.0 | CSV output |
| `Pillow` | ≥10.0.0 | Image handling (EasyOCR dependency) |
