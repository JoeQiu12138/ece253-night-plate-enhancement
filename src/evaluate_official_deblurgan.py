
from pathlib import Path
import argparse
import warnings

import cv2
import numpy as np
import pandas as pd

from evaluate_baseline import (
    load_recognizer,
    recognize,
    edit_distance,
)
from preprocessing.learned_deblur import DeblurGANv2


ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data/labels_official.csv"
BASELINE = ROOT / "results/metrics/baseline_official.csv"
OUT_DIR = ROOT / "results/metrics"


def resize_only(image):
    """Match the GAN wrapper's upscale/downscale process."""
    h, w = image.shape[:2]

    scale = max(1.0, 128.0 / min(h, w))
    new_h = int(np.ceil(h * scale))
    new_w = int(np.ceil(w * scale))

    enlarged = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_CUBIC,
    )

    return cv2.resize(
        enlarged,
        (w, h),
        interpolation=cv2.INTER_AREA,
    )


def evaluate(recognizer, image, gt):
    full = recognize(recognizer, image)
    prediction = full[1:] if full else ""

    return {
        "prediction": prediction,
        "exact_match": int(
            len(full) == 7 and prediction == gt
        ),
        "edit_errors": edit_distance(prediction, gt),
        "gt_characters": len(gt),
    }


def summarize(df):
    print("\n===== Official Real Blur Evaluation =====")

    for method, group in df.groupby("method"):
        acc = group["exact_match"].mean()
        cer = (
            group["edit_errors"].sum()
            / group["gt_characters"].sum()
        )

        print(
            f"{method:16s} "
            f"N={len(group):3d} "
            f"Accuracy={acc:.2%} "
            f"CER={cer:.4f}"
        )

    pivot = df.pivot(
        index="crop_path",
        columns="method",
        values="exact_match",
    )

    original = pivot["identity"]

    print("\n===== Fixed / Broken =====")

    for method in ["resize_only", "deblurgan_v2"]:
        treated = pivot[method]

        fixed = int(
            ((original == 0) & (treated == 1)).sum()
        )
        broken = int(
            ((original == 1) & (treated == 0)).sum()
        )

        print(
            f"{method:16s} "
            f"Fixed={fixed} "
            f"Broken={broken} "
            f"Net={fixed-broken:+d}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    warnings.filterwarnings(
        "ignore",
        message="`nn.functional.upsample` is deprecated.*",
        category=UserWarning,
    )

    labels = pd.read_csv(
        LABELS, dtype=str
    ).fillna("")

    labels = labels[
        (labels["subset"] == "ccpd_blur")
        & (labels["split"] == "test")
    ]

    if args.limit > 0:
        labels = labels.head(args.limit)

    baseline = pd.read_csv(
        BASELINE, dtype=str
    ).fillna("").set_index("crop_path")

    suffix = (
        f"_smoke{args.limit}"
        if args.limit > 0 else ""
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / (
        f"deblur_official_real{suffix}.csv"
    )

    # Resume completed images when rerunning.
    if output.exists():
        previous = pd.read_csv(output).fillna("")
        records = previous.to_dict("records")
        completed = set(
            previous.loc[
                previous["method"] == "deblurgan_v2",
                "crop_path",
            ]
        )
    else:
        records = []
        completed = set()

    recognizer = load_recognizer()
    gan = DeblurGANv2(device="cpu")

    print(f"Selected images: {len(labels)}")
    print(f"Already completed: {len(completed)}")

    for count, (_, row) in enumerate(
        labels.iterrows(), start=1
    ):
        path = row["crop_path"]

        if path in completed:
            continue

        image = cv2.imread(str(ROOT / path))
        if image is None:
            raise FileNotFoundError(path)

        gt = row["plate_6"]
        base = baseline.loc[path]

        if base["ground_truth"] != gt:
            raise ValueError("Ground truth mismatch")

        variants = {
            "resize_only": resize_only(image),
            "deblurgan_v2": gan.deblur(image),
        }

        records.append({
            "subset": row["subset"],
            "crop_path": path,
            "method": "identity",
            "ground_truth": gt,
            "prediction": base["prediction"],
            "exact_match": int(base["exact_match"]),
            "edit_errors": int(base["edit_errors"]),
            "gt_characters": len(gt),
        })

        for method, processed in variants.items():
            result = evaluate(
                recognizer, processed, gt
            )

            records.append({
                "subset": row["subset"],
                "crop_path": path,
                "method": method,
                "ground_truth": gt,
                **result,
            })

        if count % 20 == 0:
            pd.DataFrame(records).to_csv(
                output, index=False
            )
            print(f"Processed {count}/{len(labels)}")

    df = pd.DataFrame(records)
    df.to_csv(output, index=False)

    summarize(df)
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
