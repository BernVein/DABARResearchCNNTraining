import shutil
from pathlib import Path

DATASETS = Path(r"C:\Users\SBCAdmin\Documents\PROJECT\PROJECT_FILES\dataset")
SOURCES = {
    "tapped": DATASETS / "rice_bran_medlings_tapped",
    "scraped": DATASETS / "rice_bran_medlings_scraped",
}
OUTPUT = DATASETS / "rice_bran_midlings_combined"

# <label>/<batch>/<photo> from every source -> OUTPUT/<label>/<source>_<batch>/<photo>
# The <source>_ prefix keeps batches apart, and generate_manifest.ipynb splits each source on its own.
count = 0
for source, folder in SOURCES.items():
    for image in sorted(folder.glob("*/*/*")):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        target = OUTPUT / image.parent.parent.name / f"{source}_{image.parent.name}" / image.name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, target)
        count += 1

print(f"{count} photos from {len(SOURCES)} sources in {OUTPUT}")
