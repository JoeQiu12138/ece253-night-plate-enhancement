
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
)

from evaluate_baseline import (
    load_recognizer,
    recognize,
    edit_distance,
)

from preprocessing.classical_deblur import (
    motion_psf,
    simulate_blur,
    wiener_deblur,
    rl_deblur,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/metrics/deblur_synthetic.csv"
FIGURE = ROOT / "results/figures/deblur_synthetic.png"

# Initial smoke-test settings, not final hyperparameters
BLUR_CASES = [(9, 0), (13, 45)]
METHODS = ["original", "blurred", "wiener", "rl"]


def evaluate_prediction(model, image, gt):
    full = recognize(model, image)
    pred = full[1:] if full else ""

    exact = int(len(full) == 7 and pred == gt)
    errors = edit_distance(pred, gt)
    return pred, exact, errors


def main():
    model = load_recognizer()
    labels = pd.read_csv(
        ROOT / "data/labels.csv",
        dtype=str,
    ).fillna("")

    base = labels[labels["subset"] == "ccpd_base"]
    rng = np.random.default_rng(253)

    records = []
    preview = None

    for _, row in base.iterrows():
        original = cv2.imread(str(ROOT / row["crop_path"]))
        if original is None:
            raise FileNotFoundError(row["crop_path"])

        gt = row["plate_6"]

        for length, angle in BLUR_CASES:
            psf = motion_psf(length, angle)

            blurred = simulate_blur(
                original, psf,
                noise_sigma=2.0,
                rng=rng,
            )

            wiener = wiener_deblur(
                blurred, psf, K=0.01
            )
            rl = rl_deblur(
                blurred, psf, iterations=15
            )

            variants = {
                "original": original,
                "blurred": blurred,
                "wiener": wiener,
                "rl": rl,
            }

            if preview is None:
                preview = (variants, gt, length, angle)

            case_id = f"{row['crop_path']}|L{length}|A{angle}"

            for method, image in variants.items():
                pred, exact, errors = evaluate_prediction(
                    model, image, gt
                )

                if method == "original":
                    psnr = np.nan
                    ssim = np.nan
                else:
                    psnr = peak_signal_noise_ratio(
                        original, image, data_range=255
                    )
                    ssim = structural_similarity(
                        original, image,
                        channel_axis=2,
                        data_range=255,
                    )

                records.append({
                    "case_id": case_id,
                    "crop_path": row["crop_path"],
                    "length": length,
                    "angle": angle,
                    "method": method,
                    "ground_truth": gt,
                    "prediction": pred,
                    "exact_match": exact,
                    "edit_errors": errors,
                    "gt_characters": len(gt),
                    "psnr": psnr,
                    "ssim": ssim,
                })

    df = pd.DataFrame(records)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print("\n===== Synthetic Motion Blur =====")
    print(f"Clean source plates: {len(base)}")
    print(f"Synthetic blur cases: {len(base) * len(BLUR_CASES)}")

    for method in METHODS:
        rows = df[df["method"] == method]

        acc = rows["exact_match"].mean()
        cer = (
            rows["edit_errors"].sum()
            / rows["gt_characters"].sum()
        )

        print(f"\n{method}")
        print(f"  Exact Match: {acc:.2%}")
        print(f"  CER:         {cer:.4f}")

        if method != "original":
            print(f"  PSNR:        {rows['psnr'].mean():.2f} dB")
            print(f"  SSIM:        {rows['ssim'].mean():.4f}")

    # Paired comparison against the blurred input
    pivot = df.pivot(
        index="case_id",
        columns="method",
        values="exact_match",
    )

    baseline = pivot["blurred"]

    print("\n===== Fixed / Broken vs Blurred =====")

    for method in ("wiener", "rl"):
        treated = pivot[method]

        fixed = ((baseline == 0) & (treated == 1)).sum()
        broken = ((baseline == 1) & (treated == 0)).sum()

        print(
            f"{method:8s} "
            f"Fixed={fixed} "
            f"Broken={broken} "
            f"Net={fixed - broken:+d}"
        )

    # Visual comparison
    if preview is not None:
        images, gt, length, angle = preview

        fig, axes = plt.subplots(
            2, 2, figsize=(12, 5)
        )

        for ax, method in zip(axes.flat, METHODS):
            rgb = cv2.cvtColor(
                images[method], cv2.COLOR_BGR2RGB
            )
            ax.imshow(rgb)
            ax.set_title(method.upper())
            ax.axis("off")

        fig.suptitle(
            f"GT: {gt} | Motion PSF: L={length}, angle={angle}"
        )
        plt.tight_layout()
        FIGURE.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIGURE, dpi=180)
        plt.close()

    print(f"\nSaved metrics: {OUTPUT}")
    print(f"Saved figure: {FIGURE}")


if __name__ == "__main__":
    main()
