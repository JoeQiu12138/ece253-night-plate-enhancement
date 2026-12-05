
from pathlib import Path
from collections import Counter
import csv
import hashlib
import random

import cv2

from prepare_ccpd import parse_ccpd_filename, crop_plate


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/ccpd_official"
CROP_DIR = ROOT / "data/crops_official"
LABEL_FILE = ROOT / "data/labels_official.csv"

TARGETS = {
    "ccpd_base": 500,
    "ccpd_db": 500,
    "ccpd_blur": 500,
    "ccpd_challenge": 300,
}

SEED = 253


def assign_split(plate, subset):
    # Custom plate-grouped validation split for Base.
    # Other difficult subsets are held out for testing.
    if subset != "ccpd_base":
        return "test"

    key = f"ECE253|{plate}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64

    return "val" if value < 0.20 else "test"


def find_images(subset):
    folders = [
        path
        for path in SOURCE.rglob(subset)
        if path.is_dir()
    ]

    if not folders:
        raise FileNotFoundError(
            f"Cannot find {subset} under {SOURCE}"
        )

    images = []
    for folder in folders:
        images.extend(
            p for p in folder.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

    return sorted(set(images))


def main():
    rng = random.Random(SEED)
    CROP_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    for subset, target in TARGETS.items():
        images = find_images(subset)

        if len(images) < target:
            raise RuntimeError(
                f"{subset}: only {len(images)} images "
                f"available; need {target}"
            )

        selected = rng.sample(images, target)
        output_dir = CROP_DIR / subset
        output_dir.mkdir(parents=True, exist_ok=True)

        count = 0

        for path in selected:
            try:
                info = parse_ccpd_filename(path)
                image = cv2.imread(str(path))

                if image is None:
                    raise ValueError("Cannot read image")

                crop = crop_plate(image, info["bbox"])

                if crop.size == 0:
                    raise ValueError("Empty crop")

                output = output_dir / path.name

                if not cv2.imwrite(str(output), crop):
                    raise ValueError("Cannot save crop")

                records.append({
                    "subset": subset,
                    "split": assign_split(
                        info["plate"], subset
                    ),
                    "source_path": str(path),
                    "crop_path": str(output),
                    "plate": info["plate"],
                    "plate_6": info["plate_6"],
                    "brightness": info["brightness"],
                    "blurriness": info["blurriness"],
                })

                count += 1

            except (ValueError, IndexError) as exc:
                print(f"Skipped {path.name}: {exc}")

        print(f"{subset}: {count}/{target} processed")

    if len(records) != sum(TARGETS.values()):
        raise RuntimeError(
            "Some sampled images failed. "
            "Review them before final evaluation."
        )

    LABEL_FILE.parent.mkdir(parents=True, exist_ok=True)

    with LABEL_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=records[0].keys()
        )
        writer.writeheader()
        writer.writerows(records)

    print("\n===== Official Dataset Prepared =====")
    print("Total:", len(records))
    print("Splits:", dict(Counter(
        r["split"] for r in records
    )))
    print("Labels:", LABEL_FILE)


if __name__ == "__main__":
    main()
