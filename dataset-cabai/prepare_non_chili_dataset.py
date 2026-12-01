"""Prepare the reviewed non-chili examples in the train/val/test folders."""
import csv
import random
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LOCAL_DIR = ROOT / "public" / "images"
COMMONS_DIR = ROOT / "dataset_cabai_unified" / "non_cabai_curated"
DEST_ROOT = ROOT / "dataset_cabai_unified"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# These local photos visibly contain chili or mixed produce where chili may
# appear, so they must not be mislabeled as the negative class.
EXCLUDED_LOCAL = {
    "bukan-cabai1.jpg", "bukan-cabai2.jpg", "bukan-cabai3.jpg",
    "bukan-cabai7.jpg", "bukan-cabai9.jpg", "bukan-cabai14.jpg",
    "bukan-cabai15.jpg",
}


def main():
    local = [p for p in LOCAL_DIR.iterdir()
             if p.is_file() and p.suffix.lower() in EXTENSIONS
             and p.name.lower() != "contact-sheet.jpg"
             and p.name.lower() not in EXCLUDED_LOCAL]
    commons = [p for p in COMMONS_DIR.iterdir()
               if p.is_file() and p.suffix.lower() in EXTENSIONS
               and p.name.lower() != "contact-sheet.jpg"]
    sources = [(p, "user") for p in local] + [(p, "Wikimedia Commons") for p in commons]
    random.Random(20261201).shuffle(sources)

    n = len(sources)
    n_train = round(n * 0.70)
    n_val = round(n * 0.15)
    splits = {
        "train": sources[:n_train],
        "val": sources[n_train:n_train + n_val],
        "test": sources[n_train + n_val:],
    }

    manifest = []
    for split, items in splits.items():
        target_dir = DEST_ROOT / split / "Bukan Cabai"
        target_dir.mkdir(parents=True, exist_ok=True)
        for source, origin in items:
            target_name = f"{origin[:1]}_{source.name}"
            target = target_dir / target_name
            shutil.copy2(source, target)
            manifest.append({"split": split, "file": target_name, "source": str(source.relative_to(ROOT))})

    manifest_path = ROOT / "NON_CABAI_SPLIT.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "file", "source"])
        writer.writeheader()
        writer.writerows(manifest)

    shutil.copy2(COMMONS_DIR / "attribution.csv", ROOT / "NON_CABAI_ATTRIBUTION.csv")

    print(f"Total foto negatif yang disiapkan: {n}")
    for split, items in splits.items():
        print(f"{split}: {len(items)}")
    print(f"Manifest: {manifest_path}")
    print(f"Wikimedia attribution: {ROOT / 'NON_CABAI_ATTRIBUTION.csv'}")


if __name__ == "__main__":
    main()
