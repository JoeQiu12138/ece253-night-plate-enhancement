# When Does Enhancement Help? Low-Light and Motion-Blur Preprocessing for Night-Time License Plate Recognition

ECE 253 (Digital Image Processing), UC San Diego, Fall 2026. Team **=love**: Jingjie Qiu and Tien-Ning Lee.

We measure whether low-light enhancement and motion deblurring make a **frozen** license plate recognizer read more plates. Everything except the preprocessing stays fixed:

- the plate crop;
- the recognizer: LPRNet for Chinese CCPD plates, PP-OCR via RapidOCR for our US plates;
- the metric: exact plate accuracy, plus paired fixed/broken counts and a McNemar test.

We run this on 1,693 CCPD test plates and on 130 night photos of 14 cars that we took ourselves.

- Report: [`report/ECE253_Final_Report_love.pdf`](report/ECE253_Final_Report_love.pdf)
- Slides: [`presentation/ECE253_Final_love.pdf`](presentation/ECE253_Final_love.pdf)

## Main results

| Setting | No processing | Best existing method | Ours |
|---|---|---|---|
| Our dark shots (36), PP-OCR | 2.8% | gamma 41.7% | **adaptive γ → NLM 50.0%** (17 fixed / 0 broken) |
| CCPD test (1,693), LPRNet | 27.6% | all ≤ 26.7% | **TD-CE 30.3%** (p = 0.003); brightness router 29.6% (p < 0.001) |
| Our blur shots (56), PP-OCR | 10.7% | DeblurGAN-v2 14.3% | **OCR-chosen PSF + DeblurGAN-v2 16.1%** |
| CCPD-Blur (500), LPRNet | 12.0% | DeblurGAN-v2 11.2% | gate keeps the input: 12.0% |
| Our dark + blur shots (22), PP-OCR | 0% | enhance only 13.6% | (enhancement only) |
| CCPD-Challenge (300), LPRNet | 34.7% | DeblurGAN-v2 only 36.3% | (learned deblurring only) |

Takeaways:

- Enhancement helps when the artifact hides the plate, and costs 1–3 points on ordinary plates.
- An enhancer trained through the recognizer's own loss (TD-CE) is the only one that beats no processing on CCPD, but it is tied to that recognizer.
- Blind deconvolution hurts recognition on both datasets.
- With both artifacts, the dominant one decides: enhance near-black plates, use learned deblurring on brighter ones, and avoid blind deconvolution.

## Repository layout

```
src/                      project code: CCPD preparation, baselines, preprocessing methods
  preprocessing/          classical_lowlight.py (gamma, CLAHE), learned_lowlight.py (Zero-DCE wrapper),
                          classical_deblur.py (motion PSF, Wiener, Richardson–Lucy), learned_deblur.py (DeblurGAN-v2 wrapper)
experiments/
  ccpd/                   CCPD experiments: low light, blur, combined, gates (common.py holds the frozen LPRNet + scoring)
  tdce/                   TD-CE (task-driven curve enhancement): training, evaluation, gate, trained weights tdce_bc.pt
  own_data/               our photos: HEIC decoding, plate localization, baselines, blur, combined, improved low light
  figures/                scripts that make every figure, the slide deck (build_final.js) and the report tables
results/
  ccpd/                   per-image CSVs for every CCPD experiment + README with all tables
  tdce/                   TD-CE per-image evaluation and training log
  own_data/               per-image results on our photos (plate strings removed, see Privacy)
data/
  own_dataset_masked/     130 photos (1200 px, plates pixelated), manifest_public.csv, plate_boxes_3000px.csv
  ccpd_splits/            the CCPD file names in our test sample and validation set
report/                   final report PDF and its LaTeX source
presentation/             final presentation PDF
```

## Reproducing

1. **Environment** (Python ≥ 3.10):
   ```bash
   uv sync                                          # or: pip install -r requirements.txt
   pip install rapidocr_onnxruntime pillow-heif scipy
   ```
2. **Third-party code and weights.** Clone these at the commits we used, into `third_party/`:
   ```bash
   git clone https://github.com/ithmz/LPRNet_Pytorch.git third_party/lprnet && git -C third_party/lprnet checkout 10e116d
   git clone https://github.com/Li-Chongyi/Zero-DCE.git third_party/zero_dce && git -C third_party/zero_dce checkout e0f4adc
   git clone https://github.com/VITA-Group/DeblurGANv2.git third_party/deblurganv2 && git -C third_party/deblurganv2 checkout c16bd9f
   ```
   Then download the DeblurGAN-v2 `fpn_mobilenet.h5` weights linked in its README and save them to `models/deblurganv2/fpn_mobilenet.h5`. The LPRNet weights (`weights/Final_LPRNet_model.pth`) and the Zero-DCE weights (`Zero-DCE_code/snapshots/Epoch99.pth`) come with their repositories.
3. **CCPD2019.** Download it from https://github.com/detectRecog/CCPD.
   - Our test sample and validation images are listed in `data/ccpd_splits/`; the crops are built by `experiments/ccpd/prep_cloud.py`.
   - The TD-CE training crops are built by `experiments/tdce/crop_train_device.py`. It uses every CCPD image not in those two lists: all of ccpd_db, plus hash-selected base, challenge and weather images.
4. **Run.** Each script's docstring gives its usage. The main entry points:
   - `experiments/ccpd/ccpd_lowlight.py`, then `analyze_lowlight.py` and `crop_luma_gate.py`
   - `experiments/tdce/tdce.py <project_root> <train94.pkl> <out.pt> curve_bc` trains TD-CE (about 15 min per epoch on 2 CPU cores); `eval_tdce.py` and `gate_tdce.py` evaluate it
   - `experiments/ccpd/ccpd_blur.py`, then `analyze_blur_gate.py`
   - `experiments/ccpd/ccpd_combined.py`, then `analyze_blur_comb.py`
   - our photos, run from a working folder that holds `manifest.csv`, `boxes_final.csv` and the 3000-px decodes: `experiments/own_data/baseline.py`, `blur_eval.py`, `combined.py`, `improve_lowlight_own.py`, and `experiments/tdce/own_tdce.py`
5. **Tables and figures.** `experiments/figures/make_assets.py` rebuilds every report table from the CSVs in `results/`.

Notes:

- LPRNet's global-context normalization averages over the whole batch. All our evaluations use per-sample normalization, which is identical to running batch size 1 (see `experiments/tdce/tdce.py`).
- Thresholds and gates were tuned only on the CCPD validation set.

## Privacy

The cars in our photos belong to other people. For that reason:

- Every released photo has the plate region pixelated.
- A text detector was run over all released photos to catch any other readable plate.
- Plate strings and raw recognizer outputs are removed from the released per-image results; exact-match and edit-distance columns are kept, so every accuracy can be recomputed.

Because the plates are hidden, our own-data numbers cannot be re-derived from the released photos. The unmasked photos are available to the course staff on request.

## Citation of methods and data

- CCPD: Xu et al., ECCV 2018.
- LPRNet: Zherzdev and Gruzdev, arXiv:1806.10447.
- PP-OCR: Du et al., arXiv:2009.09941.
- Zero-DCE: Guo et al., CVPR 2020.
- DeblurGAN-v2: Kupyn et al., ICCV 2019.

Full references are in the report.

## Contribution

Jingjie Qiu 50%, Tien-Ning Lee 50%.

## License

Our code is released under the MIT License (see `LICENSE`). Third-party code and weights keep their own licenses: LPRNet_Pytorch (Apache-2.0), Zero-DCE and DeblurGAN-v2 (see their repositories). CCPD is distributed by its authors under their terms and is not redistributed here.
