
from pathlib import Path
import cv2
import pandas as pd

from preprocessing.learned_deblur import DeblurGANv2

ROOT = Path(__file__).resolve().parents[1]

# Load first blurred plate
df = pd.read_csv(ROOT / "data/labels.csv")
row = df[df["subset"] == "ccpd_blur"].iloc[0]

image = cv2.imread(str(ROOT / row["crop_path"]))
assert image is not None, "Cannot load image"

# Load pretrained DeblurGAN-v2
model = DeblurGANv2(device="cpu")

# Run inference
result = model.deblur(image)

print("Original shape:", image.shape)
print("Result shape:", result.shape)

assert result.shape == image.shape

# Save visual comparison
output_dir = ROOT / "results/figures"
output_dir.mkdir(parents=True, exist_ok=True)

comparison = cv2.hconcat([image, result])
output_path = output_dir / "deblurgan_test.png"

cv2.imwrite(str(output_path), comparison)

print("Saved:", output_path)
print("DeblurGAN-v2 test completed!")
