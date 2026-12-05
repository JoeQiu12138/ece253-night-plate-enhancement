
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
LPR_DIR = ROOT / "third_party" / "lprnet"

sys.path.insert(0, str(LPR_DIR))

from data.load_data import CHARS
from model.LPRNet import build_lprnet

LABELS = ROOT / "data" / "labels.csv"
OUTPUT = ROOT / "results" / "metrics" / "baseline.csv"
WEIGHTS = LPR_DIR / "weights" / "Final_LPRNet_model.pth"

DEVICE = torch.device("cpu")
BLANK = len(CHARS) - 1


def load_recognizer():
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Missing model: {WEIGHTS}")

    model = build_lprnet(
        lpr_max_len=8,
        phase=False,
        class_num=len(CHARS),
        dropout_rate=0,
    )

    state = torch.load(
        WEIGHTS,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model


def preprocess(image):
    # Same preprocessing as LPRNet repository
    image = cv2.resize(image, (94, 24))
    image = image.astype(np.float32)
    image = (image - 127.5) * 0.0078125
    image = np.transpose(image, (2, 0, 1))

    return torch.from_numpy(image.copy()).unsqueeze(0)


def ctc_decode(logits):
    indices = logits.argmax(dim=1)[0].cpu().tolist()
    result = []
    previous = None

    for idx in indices:
        if idx != BLANK and idx != previous:
            result.append(CHARS[idx])
        previous = idx

    return "".join(result)


@torch.inference_mode()
def recognize(model, image):
    tensor = preprocess(image).to(DEVICE)
    logits = model(tensor)
    return ctc_decode(logits)


def edit_distance(a, b):
    previous = list(range(len(b) + 1))

    for i, char_a in enumerate(a, start=1):
        current = [i]

        for j, char_b in enumerate(b, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (char_a != char_b),
            ))

        previous = current

    return previous[-1]


def main():
    model = load_recognizer()
    df = pd.read_csv(LABELS, dtype=str).fillna("")

    records = []

    for _, row in df.iterrows():
        image_path = ROOT / row["crop_path"]
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        prediction = recognize(model, image)
        ground_truth = row["plate_6"]

        # CCPD plate has 7 characters.
        # Proposal scores the six after province.
        prediction_6 = prediction[1:] if prediction else ""

        exact = int(
            len(prediction) == 7
            and prediction_6 == ground_truth
        )
        errors = edit_distance(prediction_6, ground_truth)

        records.append({
            "subset": row["subset"],
            "crop_path": row["crop_path"],
            "ground_truth": ground_truth,
            "prediction": prediction_6,
            "prediction_full": prediction,
            "exact_match": exact,
            "edit_errors": errors,
            "gt_characters": len(ground_truth),
        })

    results = pd.DataFrame(records)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False)

    print("\n===== LPRNet Baseline =====")

    for subset, group in results.groupby("subset"):
        acc = group["exact_match"].mean()
        cer = (
            group["edit_errors"].sum()
            / group["gt_characters"].sum()
        )

        print(
            f"{subset:18s} "
            f"N={len(group):3d} "
            f"Exact Match={acc:.2%} "
            f"CER={cer:.4f}"
        )

    overall_acc = results["exact_match"].mean()
    overall_cer = (
        results["edit_errors"].sum()
        / results["gt_characters"].sum()
    )

    print(f"\nOverall Exact Match: {overall_acc:.2%}")
    print(f"Overall CER: {overall_cer:.4f}")

    print("\nSample predictions:")
    print(
        results[
            ["subset", "ground_truth", "prediction", "exact_match"]
        ].head(10).to_string(index=False)
    )

    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
