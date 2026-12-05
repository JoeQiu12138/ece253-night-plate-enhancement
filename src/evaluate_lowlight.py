
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from evaluate_baseline import (
    load_recognizer,
    recognize,
    edit_distance,
)
from preprocessing.classical_lowlight import enhance_lowlight


ROOT = Path(__file__).resolve().parents[1]
METHODS = ["identity", "gamma", "clahe", "clahe_gamma"]

OUTPUT = ROOT / "results/metrics/lowlight_classical.csv"
FIGURE = ROOT / "results/figures/lowlight_comparison.png"


def main():
    model = load_recognizer()
    labels = pd.read_csv(
        ROOT / "data/labels.csv",
        dtype=str,
    ).fillna("")

    records = []

    for _, row in labels.iterrows():
        image = cv2.imread(str(ROOT / row["crop_path"]))
        if image is None:
            raise FileNotFoundError(row["crop_path"])

        gt = row["plate_6"]

        for method in METHODS:
            enhanced = enhance_lowlight(image, method)
            prediction_full = recognize(model, enhanced)
            prediction = (
                prediction_full[1:]
                if prediction_full else ""
            )

            exact = int(
                len(prediction_full) == 7
                and prediction == gt
            )

            records.append({
                "subset": row["subset"],
                "crop_path": row["crop_path"],
                "method": method,
                "ground_truth": gt,
                "prediction": prediction,
                "exact_match": exact,
                "edit_errors": edit_distance(prediction, gt),
                "gt_characters": len(gt),
            })

    df = pd.DataFrame(records)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print("\n===== Classical Low-light Evaluation =====")

    for subset in sorted(df["subset"].unique()):
        print(f"\n{subset}")
        group = df[df["subset"] == subset]

        for method in METHODS:
            rows = group[group["method"] == method]

            accuracy = rows["exact_match"].mean()
            cer = (
                rows["edit_errors"].sum()
                / rows["gt_characters"].sum()
            )

            print(
                f"  {method:14s} "
                f"Accuracy={accuracy:6.2%} "
                f"CER={cer:.4f}"
            )

    print("\n===== Fixed / Broken Cases =====")

    pivot = df.pivot(
        index="crop_path",
        columns="method",
        values="exact_match",
    )

    baseline = pivot["identity"]

    for method in METHODS[1:]:
        treated = pivot[method]

        fixed = ((baseline == 0) & (treated == 1)).sum()
        broken = ((baseline == 1) & (treated == 0)).sum()

        print(
            f"{method:14s} "
            f"Fixed={fixed:2d} "
            f"Broken={broken:2d} "
            f"Net={fixed - broken:+d}"
        )

    # Generate visual comparison using a DB sample.
    samples = labels[labels["subset"] == "ccpd_db"]

    if not samples.empty:
        # Pick the darkest crop for visual comparison.
        candidates = []

        for _, row in samples.iterrows():
            img = cv2.imread(str(ROOT / row["crop_path"]))
            if img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                candidates.append((gray.mean(), img))

        if candidates:
            _, image = min(candidates, key=lambda x: x[0])

            fig, axes = plt.subplots(
                1, len(METHODS), figsize=(15, 4)
            )

            for ax, method in zip(axes, METHODS):
                processed = enhance_lowlight(image, method)
                rgb = cv2.cvtColor(
                    processed, cv2.COLOR_BGR2RGB
                )

                ax.imshow(rgb)
                ax.set_title(method)
                ax.axis("off")

            plt.tight_layout()
            FIGURE.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(FIGURE, dpi=180)
            plt.close()

    print(f"\nSaved metrics: {OUTPUT}")
    print(f"Saved figure: {FIGURE}")


if __name__ == "__main__":
    main()
