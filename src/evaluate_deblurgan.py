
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
)
from preprocessing.learned_deblur import DeblurGANv2


ROOT = Path(__file__).resolve().parents[1]
METRIC_DIR = ROOT / "results/metrics"
FIG_DIR = ROOT / "results/figures"

BLUR_CASES = [(9, 0), (13, 45)]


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


def print_metrics(df):
    for method, group in df.groupby("method", sort=False):
        acc = group["exact_match"].mean()
        cer = (
            group["edit_errors"].sum()
            / group["gt_characters"].sum()
        )

        print(
            f"{method:15s} "
            f"N={len(group):3d} "
            f"Accuracy={acc:6.2%} "
            f"CER={cer:.4f}"
        )

        if "psnr" in group and group["psnr"].notna().any():
            print(
                f"  PSNR={group['psnr'].mean():.2f} dB "
                f"SSIM={group['ssim'].mean():.4f}"
            )


def print_fixed_broken(df, baseline, candidate):
    pivot = df.pivot(
        index="case_id",
        columns="method",
        values="exact_match",
    )

    a = pivot[baseline]
    b = pivot[candidate]

    fixed = ((a == 0) & (b == 1)).sum()
    broken = ((a == 1) & (b == 0)).sum()

    print(
        f"{candidate} vs {baseline}: "
        f"Fixed={fixed}, Broken={broken}, "
        f"Net={fixed - broken:+d}"
    )


def main():
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    recognizer = load_recognizer()
    gan = DeblurGANv2(device="cpu")

    labels = pd.read_csv(
        ROOT / "data/labels.csv", dtype=str
    ).fillna("")

    # -----------------------------------
    # Part A: Synthetic Blur Evaluation
    # -----------------------------------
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

            # Same settings and RNG order as
            # the previous synthetic experiment.
            blurred = simulate_blur(
                original, psf,
                noise_sigma=2.0,
                rng=rng,
            )

            restored = gan.deblur(blurred)

            if preview is None:
                preview = (original, blurred, restored)

            case_id = (
                f"{row['crop_path']}|"
                f"L{length}|A{angle}"
            )

            for method, image in [
                ("blurred", blurred),
                ("deblurgan_v2", restored),
            ]:
                result = evaluate(recognizer, image, gt)

                records.append({
                    "case_id": case_id,
                    "crop_path": row["crop_path"],
                    "length": length,
                    "angle": angle,
                    "method": method,
                    "ground_truth": gt,
                    **result,
                    "psnr": peak_signal_noise_ratio(
                        original, image, data_range=255
                    ),
                    "ssim": structural_similarity(
                        original, image,
                        channel_axis=2,
                        data_range=255,
                    ),
                })

    new_df = pd.DataFrame(records)

    # Combine with previous Wiener/RL results,
    # verifying the synthetic input is identical.
    previous = pd.read_csv(
        METRIC_DIR / "deblur_synthetic.csv"
    )

    old_blur = previous[
        previous["method"] == "blurred"
    ].set_index("case_id")

    new_blur = new_df[
        new_df["method"] == "blurred"
    ].set_index("case_id")

    if (
        set(old_blur.index) != set(new_blur.index)
        or not old_blur["prediction"].sort_index().equals(
            new_blur["prediction"].sort_index()
        )
        or not np.allclose(
            old_blur["psnr"].sort_index(),
            new_blur["psnr"].sort_index(),
            atol=1e-5,
        )
    ):
        raise RuntimeError(
            "Synthetic cases differ from the previous "
            "experiment. Do not combine their results."
        )

    combined = pd.concat(
        [
            previous,
            new_df[new_df["method"] == "deblurgan_v2"],
        ],
        ignore_index=True,
    )

    combined.to_csv(
        METRIC_DIR / "deblur_synthetic_with_gan.csv",
        index=False,
    )

    print("\n===== Synthetic Blur Comparison =====")
    print_metrics(combined)
    print("\n===== Fixed / Broken =====")
    for method in ["wiener", "rl", "deblurgan_v2"]:
        print_fixed_broken(combined, "blurred", method)

    # Visual comparison
    if preview is not None:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))

        for ax, image, title in zip(
            axes,
            preview,
            ["Original", "Blurred", "DeblurGAN-v2"],
        ):
            ax.imshow(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            )
            ax.set_title(title)
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(
            FIG_DIR / "deblurgan_synthetic_comparison.png",
            dpi=180,
        )
        plt.close()

    # -----------------------------------
    # Part B: Real CCPD-Blur Evaluation
    # -----------------------------------
    blur_set = labels[
        labels["subset"] == "ccpd_blur"
    ]

    real_records = []

    for _, row in blur_set.iterrows():
        image = cv2.imread(str(ROOT / row["crop_path"]))
        if image is None:
            raise FileNotFoundError(row["crop_path"])

        restored = gan.deblur(image)
        gt = row["plate_6"]

        for method, processed in [
            ("identity", image),
            ("deblurgan_v2", restored),
        ]:
            result = evaluate(
                recognizer, processed, gt
            )

            real_records.append({
                "case_id": row["crop_path"],
                "crop_path": row["crop_path"],
                "method": method,
                "ground_truth": gt,
                **result,
            })

    real_df = pd.DataFrame(real_records)

    real_df.to_csv(
        METRIC_DIR / "deblur_real_with_gan.csv",
        index=False,
    )

    print("\n===== Real CCPD-Blur Comparison =====")
    print_metrics(real_df)
    print("\n===== Fixed / Broken =====")
    print_fixed_broken(
        real_df, "identity", "deblurgan_v2"
    )

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
