# CCPD final experiments (12/1), team =love

Recognizer: frozen CCPD LPRNet (94×24, greedy CTC). Confidence = mean max-softmax over emitting frames.
Scoring: exact = the prediction has 7 characters and the last 6 match `plate_6`. CER is computed over those 6 characters. Significance uses the McNemar exact test on paired fixed/broken counts versus identity.

## Data

CCPD2019 was downloaded and only the needed images were extracted (`scripts/catparts.py | xz -dc | scripts/extract_sel.py`, then `scripts/prep_cloud.py`).

- **Test:** the same seed-253 sample as the earlier baseline. 1,800 images (base 400, db 500, blur 500, challenge 300). The low-light run scored 1,693 of them. `plate_6` was checked against the old labels.
- **Validation:** 606 extra images (base 139, db 307, challenge 160), chosen by hash and disjoint from test. All thresholds and margins were tuned on validation only.
- **Crops:**
  - Low light uses tight crops resized to 188×48.
  - Blur and combined use margin crops (60% padding) resized so the plate is 188 px wide; the plate box is cut out after processing.
  - The identity baselines differ between the two crop types, for example CCPD-Blur identity is 5.4% on tight crops and 12.0% on margin crops.

## A. Low light: `ccpd_lowlight.py`, `analyze_lowlight.py`, `crop_luma_gate.py`

| Method | all test (1,693) | base | db | fixed / broken vs identity |
|---|---|---|---|---|
| identity | **27.58%** | 81.17% | 12.8% | |
| gamma 0.6 | 26.05% | 77.10% | 12.2% | 40 / 66 (p = 0.015) |
| CLAHE | 26.52% | 77.10% | 12.0% | 67 / 85 |
| CLAHE+γ | 25.63% | 73.54% | 12.8% | 72 / 105 (p = 0.016) |
| Zero-DCE | 26.28% | 75.06% | 12.6% | 64 / 86 |
| adaptive γ | 26.70% | 80.15% | 9.8% | 29 / 44 |
| adaptive γ → NLM | 24.93% | 81.17% | 9.2% | 28 / 73 (p < 0.001) |
| select(conf), all candidates | 26.52% | | 11.8% | 40 / 58 |
| gate on CCPD brightness (val-tuned) | 27.58% | | | 0 / 0 |
| **gate on crop luminance, τ = 5 (val-tuned, picks Zero-DCE)** | **27.58%** | | | 0 / 0, fires on 0 of 1,693 |

- Applying enhancement unconditionally costs 1–3 points on CCPD, mostly on images that are already well lit (base).
- **Why CCPD and our own data disagree:**
  - The median crop luminance is 27.9 for CCPD-DB and 102–106 for base and challenge.
  - Our own dark shots are 0–7.5, a range CCPD never reaches.
- The validation-tuned gate learned to enhance only below luminance 5. That means:
  - On CCPD it never fires, so it does no harm.
  - On our dark shots it fires on 35 of 36. The validation-chosen operator (Zero-DCE) then gives 36.1%, versus 2.8% for identity. With our operator (adaptive γ → NLM) the gate gives 50.0%.
- **Caveat:** we chose adaptive γ → NLM after looking at our own data, which has no separate validation split.

### A+. Task-driven curve enhancement (TD-CE), 12/2 (`tdce/`)
**Idea.** Classical and learned enhancers are tuned to make images look good to people. TD-CE is a small Zero-DCE-style curve estimator: per pixel and per channel, 8 iterations of x ← x + a·x(1−x), plus a global-context branch.
- It is trained only through the CTC loss of the **frozen** CCPD LPRNet, with a small penalty on the curve maps.
- Its last layer starts at zero, so it begins as the identity.

**Training data.** 16,260 CCPD crops that are not in our test or validation sets: all of ccpd_db (9,215), plus hash-chosen subsets of base (3,224), challenge (2,857) and weather (964). They were cropped on the laptop from the full CCPD2019 extraction (`tdce/crop_train_device.py`).
- 90% train, 10% hold-out (hash split).
- Checkpoint picked by hold-out exact accuracy: epoch 6, 34.95% vs 32.46% for identity.
- CPU, about 15 min per epoch.

**Implementation note.** LPRNet's global-context normalization averages over the whole batch, so batched outputs depend on the batch.
- Every evaluation here uses a per-sample version, which is identical to running batch size 1 (`recognize()`).
- Training goes through the original batched forward, which gave stabler gradients.

| CCPD test (1,693) | exact | CER | fixed / broken vs identity | base | blur | challenge | db |
|---|---|---|---|---|---|---|---|
| identity | 27.58% | 0.452 | | 81.2% | 5.4% | 19.0% | 12.8% |
| best classical (CLAHE) / Zero-DCE | 26.52% / 26.28% | 0.404 / 0.427 | 67 / 85, 64 / 86 | | | | |
| **TD-CE, always on** | **30.30%** | **0.343** | **140 / 94 (p = 0.003)** | 74.0% | 11.8% | 25.0% | 17.6% |
| **TD-CE + luminance gate (crop luma < 60, τ tuned on CCPD val)** | **29.59%** | | **56 / 22 (p = 0.0002)** | **81.4%** | 8.4% | 19.7% | 16.0% |
| TD-CE + confidence gate (margin 0.1, tuned on val) | 28.23% | | 11 / 0 (p = 0.001) | 81.7% | | | 13.8% |

**By crop luminance (test), identity / Zero-DCE / TD-CE:**

| Crop luminance | n | identity | Zero-DCE | TD-CE |
|---|---|---|---|---|
| < 40 | 510 | 13.9% | 13.5% | **19.0%** |
| 40–60 | 163 | 24.5% | 22.1% | **29.4%** |
| 60–90 | 271 | 39.5% | 39.9% | 39.9% |
| ≥ 90 | 749 | 33.2% | 31.0% | 34.7% |

See `tdce/tdce_by_brightness.png`. TD-CE is the first enhancer here that beats doing nothing on CCPD, and it does so significantly.

**Validation set caveat.** On the CCPD validation set (713 images, base-heavy), always-on TD-CE scores 37.0%, below identity at 38.0%. The gated version scores 39.1%.
- So the gated version is the validation-supported system.
- The always-on 30.3% on test is the better headline number, but it trades base accuracy (81 → 74%) for dark-plate accuracy.

**What TD-CE changes.** It barely brightens. Its outputs look subtle: a slight local contrast and color shift that LPRNet can use (`tdce/tdce_examples.png`). The examples in that figure were chosen from cases TD-CE fixes. Zero-DCE also fixes some of them.

**It does not transfer to a different recognizer.** On our own US-plate shots read by RapidOCR (`tdce/own_tdce.py`):
- TD-CE alone: 11.1% (identity 2.8%).
- Adaptive γ → NLM: 50.0%.
- Adaptive γ → NLM → TD-CE: 22.2%.

A task-driven enhancer is tied to the recognizer it was trained for.

**Final low-light system, routed by crop luminance (both thresholds from CCPD validation):**
- luma < 5 → adaptive γ → NLM (extreme dark)
- 5 ≤ luma < 60 → TD-CE
- otherwise → identity

Results:
- CCPD test: 29.59% (identity 27.58%, p = 0.0002). The < 5 branch never fires.
- Own dark shots: 50.0% (identity 2.8%). 34 of 36 take the γ → NLM branch and 2 take TD-CE.
- Own dark + blur: 9.1%.

## B. Motion blur: `ccpd_blur.py`, `analyze_blur_comb.py`, `analyze_blur_gate.py`

### CCPD-Blur test (500)

Each image was also scored separately within its CCPD blurriness tercile. Accuracy goes up as the score goes up, so a low score means more blur.

| Method | exact | CER | fixed / broken | most blurred (≤ 3) | middle | least (> 5) |
|---|---|---|---|---|---|---|
| identity | **12.0%** | 0.572 | | 5.2% | 15.0% | 25.9% |
| DeblurGAN-v2 | 11.2% | 0.532 | 8 / 12 (p = 0.50) | 3.3% | 14.2% | 29.6% |
| Wiener, confidence-chosen PSF | 5.0% | 0.815 | 4 / 39 (p < 0.001) | 0.5% | 5.6% | 20.4% |
| Wiener (confidence PSF) + GAN | 5.6% | 0.792 | 6 / 38 | 0.5% | 6.4% | 22.2% |
| RL, no-reference PSF | 2.0% | 0.722 | 2 / 52 | | | |
| Wiener, no-reference PSF | 1.2% | 0.822 | 2 / 56 | | | |
| **gate: deblur only if confidence rises > δ (δ tuned on val)** | **12.0%** | 0.572 | 0 / 0 | | | |

- **Choosing the PSF by LPRNet confidence does not work on CCPD.** Wiener ringing makes LPRNet confidently wrong, so the search keeps the input on only 46 of 500 images. On our own data, with RapidOCR as the guide, it kept the input on 52 of 56.
- **The margin gate removes the damage but adds no gain.** On validation (CCPD-Challenge, 160 images, identity 30.0%):
  - Raising the margin steadily recovers accuracy: δ = 0 gives 13.1%, δ = 0.05 gives 27.5%, δ ≥ 0.1 gives 30.0%.
  - The best δ means "never deblur", and test then equals identity.

## C. Combined artifacts on CCPD-Challenge test (300): `ccpd_combined.py`

E = enhancement: gamma, or adaptive γ → NLM (agnlm). Wiener uses the LPRNet-confidence PSF. GAN = DeblurGAN-v2.
The dark column is the 34 images with CCPD brightness < 60. The blurry column is the 160 images with blurriness at or above the median.

| Pipeline | exact | fixed / broken | dark (34) | blurry (160) |
|---|---|---|---|---|
| GAN only | **36.33%** | 12 / 7 (p = 0.36) | 29.4% | 51.9% |
| identity | 34.67% | | 29.4% | 48.1% |
| GAN → E(agnlm) | 33.33% | 12 / 16 | 35.3% | 48.8% |
| E(gamma) → GAN | 32.00% | 14 / 22 | 35.3% | 46.2% |
| E(agnlm) | 32.00% | 11 / 19 | 35.3% | 46.9% |
| E(gamma) | 30.33% | 11 / 24 (p = 0.04) | 32.4% | 43.8% |
| any pipeline with Wiener | 22.7–25.0% | ≥ 34 broken (p < 0.001) | | |
| select(conf) over all 13 pipelines | 23.33% | 6 / 40 | 17.6% | 34.4% |

- **Enhancement helps the dark subset** (29.4% → 35.3%) and hurts the rest.
- **GAN alone is the only pipeline above identity**, and the gain is not significant.
- **Order:** GAN → E is slightly better than E → GAN with agnlm and slightly worse with gamma; the differences are within noise.
- **Confidence selection fails.** It mostly picks Wiener outputs, which have inflated confidence.
- **Exploratory, not tuned on validation:**
  - Dropping Wiener and requiring a 0.05 confidence margin gives 36.0%.
  - The best-per-image oracle over the non-Wiener pipelines is 44.3%, so there is headroom if a better selector is found.
- **Validation-tuned overall system (12/1, before TD-CE):** crop-luminance gate (τ = 5), then a deblur gate (never fires) = identity on CCPD, 34.67% on Challenge. On our own dark shots the same gate enhances.
- **12/2 update:** the low-light stage is now the luminance router from A+, so the full system is: route by luminance (γ → NLM / TD-CE / identity), then the deblur gate.
  - Its test result is the A+ row: 29.59% on the 1,693 tight-crop test images.
  - It has not been re-run on the margin-crop Challenge setup in this table.

## Files

- **`results/`**
  - Per-image CSVs: `ccpd_lowlight_candidates.csv`, `ccpd_blur_ccpd_blur_test.csv`, `ccpd_blur_ccpd_challenge_val.csv`, `ccpd_combined_challenge.csv`
  - Summary CSVs: `*_results.csv`
  - Crop luminance: `ccpd_crop_luma.csv`
  - Labels and boxes: `labels_*.csv`, `margin_boxes.csv`
- **`scripts/`**
  - Run from the folder that holds the CSVs, with `<project_root> <data_dir>` arguments as in each docstring.
  - CPU, torch 2.x. Each script calls `set_num_threads(1)` so that two shards can run in parallel.
