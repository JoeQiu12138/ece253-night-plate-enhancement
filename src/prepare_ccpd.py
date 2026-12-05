
from pathlib import Path
import csv
from collections import Counter

import cv2
import matplotlib.pyplot as plt

# Paths
RAW_DIR = Path("data/raw/ccpd_smoke")
CROP_DIR = Path("data/crops")
FIG_DIR = Path("results/figures")
LABEL_FILE = Path("data/labels.csv")

SUBSETS = [
    "ccpd_base",
    "ccpd_db",
    "ccpd_blur",
    "ccpd_challenge",
]

# Official CCPD character dictionaries
PROVINCES = (
    "皖 沪 津 渝 冀 晋 蒙 辽 吉 黑 苏 浙 京 闽 "
    "赣 鲁 豫 鄂 湘 粤 桂 琼 川 贵 云 藏 "
    "陕 甘 青 宁 新 警 学 O"
).split()

ALPHABETS = list("ABCDEFGHJKLMNPQRSTUVWXYZ") + ["O"]
ADS = list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789") + ["O"]


def parse_ccpd_filename(path):
    parts = path.stem.split("-")

    if len(parts) != 7:
        raise ValueError("Invalid CCPD filename")

    # Bounding box: x1&y1_x2&y2
    p1, p2 = parts[2].split("_")
    x1, y1 = map(int, p1.split("&"))
    x2, y2 = map(int, p2.split("&"))

    # License plate characters
    indices = list(map(int, parts[4].split("_")))

    if len(indices) != 7:
        raise ValueError("Expected 7 plate characters")

    plate = (
        PROVINCES[indices[0]]
        + ALPHABETS[indices[1]]
        + "".join(ADS[i] for i in indices[2:])
    )

    return {
        "plate": plate,
        "plate_6": plate[1:],
        "bbox": (x1, y1, x2, y2),
        "brightness": int(parts[5]),
        "blurriness": int(parts[6]),
    }


def crop_plate(image, bbox, padding=0.10):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox

    pw = int((x2 - x1) * padding)
    ph = int((y2 - y1) * padding)

    x1 = max(0, x1 - pw)
    y1 = max(0, y1 - ph)
    x2 = min(w, x2 + pw)
    y2 = min(h, y2 + ph)

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid bounding box")

    return image[y1:y2, x1:x2]


def main():
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    first_sample = None
    skipped = 0

    for subset in SUBSETS:
        folder = RAW_DIR / subset

        if not folder.exists():
            print(f"Missing subset: {folder}")
            continue

        output_dir = CROP_DIR / subset
        output_dir.mkdir(parents=True, exist_ok=True)

        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            try:
                info = parse_ccpd_filename(path)

                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError("Cannot read image")

                crop = crop_plate(image, info["bbox"])

                output_path = output_dir / (path.stem + ".jpg")
                if not cv2.imwrite(str(output_path), crop):
                    raise ValueError("Cannot save crop")

                records.append({
                    "subset": subset,
                    "source_path": str(path),
                    "crop_path": str(output_path),
                    "plate": info["plate"],
                    "plate_6": info["plate_6"],
                    "brightness": info["brightness"],
                    "blurriness": info["blurriness"],
                })

                if first_sample is None:
                    first_sample = (image, crop, info)

            except (ValueError, IndexError) as e:
                skipped += 1
                print(f"Skipped {path.name}: {e}")

    if not records:
        raise RuntimeError("No valid CCPD images found.")

    with LABEL_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    # Preview original image and plate crop
    image, crop, info = first_sample
    x1, y1, x2, y2 = info["bbox"]

    marked = image.copy()
    cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 255, 0), 3)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].imshow(cv2.cvtColor(marked, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original image + bbox")

    axes[1].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Plate crop: {info['plate_6']}")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "ccpd_preview.png", dpi=150)
    plt.close()

    print(f"\nProcessed: {len(records)} images")
    print(f"Skipped: {skipped}")
    print(f"Subsets: {dict(Counter(r['subset'] for r in records))}")
    print(f"Labels: {LABEL_FILE}")
    print(f"Preview: {FIG_DIR / 'ccpd_preview.png'}")


if __name__ == "__main__":
    main()
