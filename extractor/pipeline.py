"""
pipeline.py
-----------
Orchestrates the two-stage hybrid extraction pipeline:
  Stage 1: OCR  (EasyOCR)  → raw text per image
  Stage 2: LLM  (Claude)   → structured JSON fields
"""

from extractor import ocr, llm


def run(image_dir: str) -> list:
    """
    Full pipeline: image directory → list of extracted field dicts.

    Args:
        image_dir: Path to folder containing invoice images

    Returns:
        List of dicts, one per image, with filename + 9 extracted fields
    """
    print("\n=== Stage 1: OCR Extraction ===")
    ocr_results = ocr.batch_extract(image_dir)

    print("\n=== Stage 2: LLM Field Extraction ===")
    records = llm.batch_extract(ocr_results)

    print(f"\n✓ Pipeline complete. Processed {len(records)} invoices.")
    return records
