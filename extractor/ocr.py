"""
ocr.py
------
Stage 1 of the pipeline: extract text from invoice images using EasyOCR.
Returns structured text preserving spatial layout (top-to-bottom, left-to-right),
which helps the LLM understand field proximity without hardcoded coordinates.
"""

from pathlib import Path
from typing import List, Tuple

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

# Initialise once — GPU=False for portability; set True if CUDA available
_reader = None


def get_reader():
    global _reader
    if not EASYOCR_AVAILABLE:
        raise ImportError("easyocr is not installed. Run: pip install easyocr")
    if _reader is None:
        print("Initialising EasyOCR (first run downloads model weights ~100MB)...")
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _reader


def extract_text(image_path: str) -> str:
    """
    Run EasyOCR on an image and return spatially-ordered text.

    Bounding boxes are sorted top-to-bottom, then left-to-right within
    each horizontal band (±20px tolerance). This preserves the invoice's
    label→value spatial relationship so the LLM can reason about proximity.

    Returns a plain string with newline-separated text blocks.
    """
    reader = get_reader()
    results = reader.readtext(image_path)

    if not results:
        return ""

    # results: list of (bbox, text, confidence)
    # bbox: [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
    def bbox_top(item):
        return item[0][0][1]  # y-coordinate of top-left corner

    def bbox_left(item):
        return item[0][0][0]  # x-coordinate of top-left corner

    # Sort by vertical position first, then horizontal
    sorted_results = sorted(results, key=lambda x: (round(bbox_top(x) / 20), bbox_left(x)))

    lines = [text for (_, text, conf) in sorted_results if conf > 0.3]
    return "\n".join(lines)


def batch_extract(image_dir: str, extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> List[Tuple[str, str]]:
    """
    Extract text from all images in a directory.
    Returns list of (filename, extracted_text) tuples.
    """
    image_dir = Path(image_dir)
    images = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in extensions])

    if not images:
        raise FileNotFoundError(f"No images found in {image_dir}")

    print(f"Found {len(images)} images in {image_dir}")
    results = []

    for idx, img_path in enumerate(images, 1):
        print(f"  OCR [{idx}/{len(images)}]: {img_path.name}")
        text = extract_text(str(img_path))
        results.append((img_path.name, text))

    return results
