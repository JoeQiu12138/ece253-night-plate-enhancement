
from pathlib import Path
import argparse

import cv2
import pandas as pd

from evaluate_baseline import (
    load_recognizer,
    recognize,
    edit_distance,
)


ROOT = Path(__file__).resolve().parents[1]

LABELS = ROOT / "data/labels_official.csv"
OUTPUT = ROOT / "results/metrics/baseline_official.csv"

EXPECTED = {
    "ccpd_base": 500,
    "ccpd_db": 500,
    "ccpd_blur": 500,
    "ccpd_challenge": 300,
}


def check_dataset(df):
    counts = df["subset"].value_counts().to_dict()

    if counts != EXPECTED:
        raise ValueError(
            f"Unexpected dataset counts: {counts}"
        )

    if df["crop_path"].duplicated().any():
        raise ValueError("Duplicate crop paths found")

    if not df["plate_6"].str.len().eq(6).all():
        raise ValueError("Invalid ground-truth labels")

    # Ensure Base validation and test plates
    # have no identical plate strings.
    base = df[df["subset"] == "ccpd_base"]

    val_plates = set(
        base.loc[base["split"] == "val", "plate"]
    )
    test_plates = set(
        base.loc[base["split"] == "test", "plate"]
    )

    if val_plates & test_plates:
        raise ValueError(
            "Plate labels overlap between Base val/test"
        )

    print("Dataset checks passed.")
    print("Total images:", len(df))
    print("Split counts:")
    print(df["split"].value_counts().to_string())


def print_summary(df):
    print("\n===== Official CCPD Baseline =====")

    grouped = df.groupby(
        ["split", "subset"], sort=True
    )

    for (split, subset), group in grouped:
        accuracy = group["exact_match"].mean()

        cer = (
            group["edit_errors"].sum()
            / group["gt_characters"].sum()
        )

        correct = int(group["exact_match"].sum())

        print(
            f"{split:5s} | {subset:18s} | "
            f"N={len(group):3d} | "
            f"Correct={correct:3d} | "
            f"Accuracy={accuracy:6.2%} | "
            f"CER={cer:.4f}"
        )

    print("\n===== Overall by Split =====")

    for split, group in df.groupby("split"):
        accuracy = group["exact_match"].mean()
        cer = (
            group["edit_errors"].sum()
            / group["gt_characters"].sum()
        )

        print(
            f"{split:5s} | N={len(group):4d} | "
            f"Accuracy={accuracy:.2%} | "
            f"CER={cer:.4f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Evaluate 3 samples per subset",
    )
    args = parser.parse_args()

    labels = pd.read_csv(
        LABELS, dtype=str
    ).fillna("")

    check_dataset(labels)

    if args.smoke:
        labels = (
            labels.groupby(
                "subset", group_keys=False
            ).head(3)
        )
        print("\nSmoke test: 12 images")

    recognizer = load_recognizer()
    records = []

    for index, (_, row) in enumerate(
        labels.iterrows(), start=1
    ):
        image_path = ROOT / row["crop_path"]
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        full = recognize(recognizer, image)
        prediction = full[1:] if full else ""

        ground_truth = row["plate_6"]

        exact = int(
            len(full) == 7
            and prediction == ground_truth
        )

        records.append({
            "subset": row["subset"],
            "split": row["split"],
            "crop_path": row["crop_path"],
            "ground_truth": ground_truth,
            "prediction": prediction,
            "prediction_full": full,
            "exact_match": exact,
            "edit_errors": edit_distance(
                prediction, ground_truth
            ),
            "gt_characters": len(ground_truth),
            "brightness": row["brightness"],
            "blurriness": row["blurriness"],
        })

        if index % 100 == 0:
            print(
                f"Processed {index}/{len(labels)}"
            )

    results = pd.DataFrame(records)

    print_summary(results)

    if args.smoke:
        output = OUTPUT.with_name(
            "baseline_official_smoke.csv"
        )
    else:
        output = OUTPUT

    output.parent.mkdir(
        parents=True, exist_ok=True
    )
    results.to_csv(output, index=False)

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
