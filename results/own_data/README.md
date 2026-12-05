# Results on our own photos (PP-OCR via RapidOCR)

One row per photo and method. Plate strings and raw reads are removed for privacy; `exact` (1 = whole plate read correctly), `edit_errors` and `gt_len` are kept, so every accuracy and CER in the report can be recomputed.

| File | Content |
|---|---|
| own_baseline.csv | identity / gamma / CLAHE / CLAHE+gamma / Zero-DCE on every condition, LPRNet and RapidOCR |
| own_lowlight_improved.csv | dark and dark+blur shots: adaptive gamma, NLM orders, confidence selection |
| own_blur_methods.csv | blur shots: blind Wiener / RL, DeblurGAN-v2, OCR-confidence PSF (`psf` = chosen length, angle) |
| own_combined.csv | dark+blur shots: every enhancement/deblurring order |
| own_tdce.csv | TD-CE applied to our dark shots (crop luminance included) |

`box_quality`: verified (OCR-located), manual, or estimated (plate not recorded; location from neighbouring frames).
