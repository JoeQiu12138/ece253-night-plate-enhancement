
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from evaluate_baseline import (
    load_recognizer,
    recognize,
    edit_distance,
)
from preprocessing.classical_lowlight import enhance_lowlight
from preprocessing.learned_lowlight import ZeroDCE


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/metrics/zero_dce.csv"
FIG = ROOT / "results/figures/zero_dce_comparison.png"

METHODS = ["identity", "clahe_gamma", "zero_dce"]


def main():
    recognizer = load_recognizer()
    enhancer = ZeroDCE(device="cpu")

    labels = pd.read_csv(
        ROOT / "data/labels.csv", dtype=str
    ).fillna("")

    records = []
    preview = None
    darkest_mean = float("inf")

    for _, row in labels.iterrows():
        image = cv2.imread(str(ROOT / row["crop_path"]))

        if image is None:
            raise FileNotFoundError(row["crop_path"])

        variants = {
            "identity": image,
            "clahe_gamma": enhance_lowlight(
                image, "clahe_gamma"
            ),
            "zero_dce": enhancer.enhance(image),
        }

        gt = row["plate_6"]

        for method, processed in variants.items():
            full = recognize(recognizer, processed)
            pred = full[1:] if full else ""

            records.append({
                "subset": row["subset"],
                "crop_path": row["crop_path"],
                "method": method,
                "ground_truth": gt,
                "prediction": pred,
                "exact_match": int(
                    len(full) == 7 and pred == gt
                ),
                "edit_errors": edit_distance(pred, gt),
                "gt_characters": len(gt),
            })

        if row["subset"] == "ccpd_db":
            mean = cv2.cvtColor(
                image, cv2.COLOR_BGR2GRAY
            ).mean()

            if mean < darkest_mean:
                darkest_mean = mean
                preview = (variants, gt)

    df = pd.DataFrame(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    print("\n===== Zero-DCE Evaluation =====")

    for subset, group in df.groupby("subset"):
        print(f"\n{subset}")

        for method in METHODS:
            rows = group[group["method"] == method]

            acc = rows["exact_match"].mean()
            cer = (
                rows["edit_errors"].sum()
                / rows["gt_characters"].sum()
            )

            print(
                f"{method:14s} "
                f"Accuracy={acc:.2%} "
                f"CER={cer:.4f}"
            )

    pivot = df.pivot(
        index="crop_path",
        columns="method",
        values="exact_match",
    )

    baseline = pivot["identity"]

    print("\n===== Fixed / Broken vs Original =====")

    for method in METHODS[1:]:
        treated = pivot[method]

        fixed = ((baseline == 0) & (treated == 1)).sum()
        broken = ((baseline == 1) & (treated == 0)).sum()

        print(
            f"{method:14s} "
            f"Fixed={fixed} Broken={broken} "
            f"Net={fixed - broken:+d}"
        )

    if preview is not None:
        variants, gt = preview
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))

        for ax, method in zip(axes, METHODS):
            rgb = cv2.cvtColor(
                variants[method], cv2.COLOR_BGR2RGB
            )
            ax.imshow(rgb)
            ax.set_title(method)
            ax.axis("off")

        fig.suptitle(f"Ground Truth: {gt}")
        plt.tight_layout()
        FIG.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIG, dpi=180)
        plt.close()

    print(f"\nSaved: {OUT}")
    print(f"Saved: {FIG}")


if __name__ == "__main__":
    main()

