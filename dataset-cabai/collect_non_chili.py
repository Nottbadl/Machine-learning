"""Fetch a small, attributed set of openly licensed non-chili plant photos."""
import csv
import html
import io
import re
from pathlib import Path

import requests
from PIL import Image, ImageOps


DEST = Path("dataset_cabai_unified/non_cabai_curated")
ATTRIBUTION = DEST / "attribution.csv"
API = "https://commons.wikimedia.org/w/api.php"
FILES = [
    "Pandan (screwpine) leaves.JPG", "Pandan Leaf (Pandanus amaryllifolius) 1.jpg",
    "Cucumber-leaf.jpg", "Cucumberleaf.jpg", "Cucumber leave.jpg",
    "Leaves of papaya.jpg", "Papaya tree leaves.jpg", "Papaya leaves 09.jpg",
    "Tomato Plant Leaves 01.jpg", "Tomato Plant Leaves 02.jpg", "Tomato leaf.jpg",
    "Tomato plant.jpg", "A maize plant.jpg", "Maize plant 1.jpg",
    "Lemon Leaves.jpg", "Lemon tree leaves.jpg", "Eggplant plant.jpg",
    "Eggplant Solanum melongena.jpg", "Banana plant leaf.jpg",
    "Banana Plant image.jpg", "Cocos nucifera leaves from Villupuram dt IMG 3903.JPG",
    "Orange tree leaves 134.jpeg", "Young banana plant 1.jpg",
    "Single Watermelon Leaf 2000px.jpg", "Hand Image.jpg", "Hand - Fingers.jpg",
    "Right Hand Fingers.png", "Hand, fingers - back but two of them.jpg",
    "Fingers.jpg", "Hand - Flickr - Stiller Beobachter.jpg",
    "Hand at beach photographed in light from sunrise.jpg",
    "Close up hands (Unsplash).jpg", "Palm Of Earth.jpg", "Finger.jpg",
]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
HEADERS = {"User-Agent": "ChiliDocAIStudent/1.0 (openly licensed course dataset)"}


def license_allowed(metadata):
    license_name = metadata.get("LicenseShortName", {}).get("value", "").lower()
    return license_name in {"cc0", "cc by 1.0", "cc by 2.0", "cc by 2.5", "cc by 3.0", "cc by 4.0",
                            "cc by-sa 1.0", "cc by-sa 2.0", "cc by-sa 2.5", "cc by-sa 3.0", "cc by-sa 4.0",
                            "public domain"}


def safe_name(value):
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_")[:90]
    return value or "commons_image"


def plain_text(value):
    return html.unescape(re.sub(r"<[^>]+>", " ", value or "")).strip()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    existing = {p.stem for p in DEST.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
    records = []
    session = requests.Session()
    params = {
        "action": "query", "titles": "|".join("File:" + name for name in FILES),
        "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": 1200,
        "format": "json", "formatversion": 2,
    }
    response = session.get(API, params=params, headers=HEADERS, timeout=45)
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", [])
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        if not info.get("thumburl") or not license_allowed(meta):
            print(f"Skip unavailable or unsupported license: {page.get('title')}")
            continue
        try:
            image_response = session.get(info["thumburl"], headers=HEADERS, timeout=45)
            image_response.raise_for_status()
            image = Image.open(io.BytesIO(image_response.content))
            image = ImageOps.exif_transpose(image).convert("RGB")
            if min(image.size) < 224:
                continue
            image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            stem = safe_name(Path(page["title"].split(":", 1)[-1]).stem)
            filename = f"{stem}.jpg"
            image.save(DEST / filename, "JPEG", quality=90, optimize=True)
            records.append({
                "filename": filename,
                "commons_page": "https://commons.wikimedia.org/wiki/" + requests.utils.quote(page["title"].replace(" ", "_"), safe=":_()'"),
                "author": plain_text(meta.get("Artist", {}).get("value", "Unknown")),
                "license": meta.get("LicenseShortName", {}).get("value", "Unknown"),
                "license_url": meta.get("LicenseUrl", {}).get("value", ""),
            })
        except Exception as exc:
            print(f"Skip image {page.get('title')}: {exc}")

    fields = ["filename", "commons_page", "author", "license", "license_url"]
    with ATTRIBUTION.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"Total: {len(records)} images at {DEST}")
    print(f"Attribution: {ATTRIBUTION}")


if __name__ == "__main__":
    main()
