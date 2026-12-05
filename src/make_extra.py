"""Extra CCPD material for the final experiments (team =love). Run from ece253-project/ after prepare_ccpd_official.py.

1) A validation set for tuning low-light thresholds / selection: 300 CCPD-DB + 150 CCPD-Challenge images that are
   NOT in the seed-253 sample (seed 254). Tight crops, same padding as the test crops.
2) Margin crops (padding 0.6) for every test and validation image, so deblurring has context around the plate.
   The tight box inside each margin crop is recorded.
Outputs: data/crops_val/<subset>/, data/crops_margin/<split>/<subset>/, data/labels_val.csv, data/margin_boxes.csv
"""
from pathlib import Path
import csv, random, sys
import cv2
sys.path.insert(0, "src")
from prepare_ccpd import parse_ccpd_filename, crop_plate
from prepare_ccpd_official import find_images

ROOT = Path(".")
TEST = list(csv.DictReader(open("data/labels_official.csv", encoding="utf-8")))
used = {Path(r["source_path"]).name for r in TEST}
rng = random.Random(254)
VAL_TARGETS = {"ccpd_db": 300, "ccpd_challenge": 150}

def margin_crop(image, bbox, pad=0.6):
    h, w = image.shape[:2]; x1, y1, x2, y2 = bbox; bw, bh = x2 - x1, y2 - y1
    X1, Y1 = max(0, int(x1 - pad * bw)), max(0, int(y1 - pad * bh))
    X2, Y2 = min(w, int(x2 + pad * bw)), min(h, int(y2 + pad * bh))
    return image[Y1:Y2, X1:X2], (x1 - X1, y1 - Y1, x2 - X1, y2 - Y1)

val_rows, box_rows = [], []
for subset, n in VAL_TARGETS.items():
    pool = [p for p in find_images(subset) if p.name not in used]
    for p in rng.sample(pool, n):
        info = parse_ccpd_filename(p); img = cv2.imread(str(p))
        out = ROOT / "data/crops_val" / subset / p.name; out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), crop_plate(img, info["bbox"]))
        val_rows.append(dict(subset=subset, split="val_extra", source_path=str(p), crop_path=str(out), plate=info["plate"],
                             plate_6=info["plate_6"], brightness=info["brightness"], blurriness=info["blurriness"]))
with open("data/labels_val.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=val_rows[0].keys()); w.writeheader(); w.writerows(val_rows)

for r in TEST + val_rows:
    p = Path(r["source_path"]); info = parse_ccpd_filename(p); img = cv2.imread(str(p))
    crop, box = margin_crop(img, info["bbox"])
    out = ROOT / "data/crops_margin" / r["split"] / r["subset"] / p.name; out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), crop)
    box_rows.append(dict(split=r["split"], subset=r["subset"], name=p.name, margin_path=str(out),
                         bx0=box[0], by0=box[1], bx1=box[2], by1=box[3]))
with open("data/margin_boxes.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=box_rows[0].keys()); w.writeheader(); w.writerows(box_rows)
print("val:", len(val_rows), "margin crops:", len(box_rows))
