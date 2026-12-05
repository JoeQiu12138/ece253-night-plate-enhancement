
from pathlib import Path
import argparse

import cv2
import pandas as pd

from evaluate_baseline import (
    load_recognizer,
    recognize,
    edit_distance,
)
from preprocessing.classical_lowlight import enhance_lowlight
from preprocessing.learned_lowlight import ZeroDCE


ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data/labels_official.csv"
BASELINE = ROOT / "results/metrics/baseline_official.csv"
OUT_DIR = ROOT / "results/metrics"

METHODS = [
    "identity",
    "gamma",
    "clahe",
    "clahe_gamma",
    "zero_dce",
]


def evaluate(model, image, gt):
    full = recognize(model, image)
    pred = full[1:] if full else ""

    return {
        "prediction": pred,
        "exact_match": int(
            len(full) == 7 and pred == gt
        ),
        "edit_errors": edit_distance(pred, gt),
        "gt_characters": len(gt),
    }


def summarize(df):
    print("\n===== Official Low-light Evaluation =====")

    for subset, group in df.groupby("subset"):
        print(f"\n{subset}")

        pivot = group.pivot(
            index="crop_path",
            columns="method",
            values="exact_match",
        )
        original = pivot["identity"]

        for method in METHODS:
            rows = group[group["method"] == method]

            n = len(rows)
            correct = int(rows["exact_match"].sum())
            acc = correct / n
            cer = (
                rows["edit_errors"].sum()
                / rows["gt_characters"].sum()
            )

            fixed = int(
                ((original == 0) & (pivot[method] == 1)).sum()
            )
            broken = int(
                ((original == 1) & (pivot[method] == 0)).sum()
            )

            print(
                f"{method:14s} "
                f"N={n:3d} "
                f"Acc={acc:6.2%} "
                f"CER={cer:.4f} "
                f"Fixed={fixed:3d} "
                f"Broken={broken:3d} "
                f"Net={fixed-broken:+d}"
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subset",
        choices=[
            "ccpd_base",
            "ccpd_db",
            "ccpd_blur",
            "ccpd_challenge",
            "all",
        ],
        default="ccpd_db",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit images per subset for a smoke test",
    )

    args = parser.parse_args()

    labels = pd.read_csv(
        LABELS, dtype=str
    ).fillna("")

    baseline = pd.read_csv(
        BASELINE, dtype=str
    ).fillna("")

    labels = labels[labels["split"] == "test"]

    if args.subset != "all":
        labels = labels[
            labels["subset"] == args.subset
        ]

    if args.limit > 0:
        labels = (
            labels.groupby(
                "subset", group_keys=False
            ).head(args.limit)
        )

    if labels.empty:
        raise ValueError("No images selected")

    baseline = baseline.set_index("crop_path")

    recognizer = load_recognizer()
    enhancer = ZeroDCE(device="cpu")

    records = []

    print(f"Evaluating {len(labels)} images")

    for count, (_, row) in enumerate(
        labels.iterrows(), start=1
    ):
        path = row["crop_path"]
        gt = row["plate_6"]

        image = cv2.imread(str(ROOT / path))

        if image is None:
            raise FileNotFoundError(path)

        if path not in baseline.index:
            raise ValueError(
                f"Missing baseline for {path}"
            )

        base = baseline.loc[path]

        if base["ground_truth"] != gt:
            raise ValueError(
                f"Ground truth mismatch: {path}"
            )

        variants = {
            "gamma": enhance_lowlight(
                image, "gamma"
            ),
            "clahe": enhance_lowlight(
                image, "clahe"
            ),
            "clahe_gamma": enhance_lowlight(
                image, "clahe_gamma"
            ),
            "zero_dce": enhancer.enhance(image),
        }

        records.append({
            "subset": row["subset"],
            "split": row["split"],
            "crop_path": path,
            "method": "identity",
            "ground_truth": gt,
            "prediction": base["prediction"],
            "exact_match": int(base["exact_match"]),
            "edit_errors": int(base["edit_errors"]),
            "gt_characters": len(gt),
            "brightness": row["brightness"],
            "blurriness": row["blurriness"],
        })

        for method, processed in variants.items():
            result = evaluate(
                recognizer, processed, gt
            )

            records.append({
                "subset": row["subset"],
                "split": row["split"],
                "crop_path": path,
                "method": method,
                "ground_truth": gt,
                **result,
                "brightness": row["brightness"],
                "blurriness": row["blurriness"],
            })

        if count % 50 == 0:
            print(
                f"Processed {count}/{len(labels)}"
            )

    df = pd.DataFrame(records)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    suffix = (
        f"_smoke{args.limit}"
        if args.limit > 0 else ""
    )

    output = OUT_DIR / (
        f"lowlight_official_{args.subset}{suffix}.csv"
    )

    df.to_csv(output, index=False)

    summarize(df)

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
