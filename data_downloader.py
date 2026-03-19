import kagglehub
import shutil
from pathlib import Path

source = Path('/Users/aishwaryap/.cache/kagglehub/datasets/osamahosamabdellatif/high-quality-invoice-images-for-ocr/versions/3/batch_1/batch_1/batch1_1')

dest = Path("./images")
dest.mkdir(exist_ok=True)

copied = 0
for img in sorted(source.iterdir()):
    # batch1-0331.jpg → split on '-' → '0331' → int = 331
    try:
        num = int(img.stem.split('-')[1])
        if 331 <= num <= 381:
            shutil.copy(img, dest / img.name)
            copied += 1
    except (IndexError, ValueError):
        pass

print(f"Copied {copied} images to ./images/")