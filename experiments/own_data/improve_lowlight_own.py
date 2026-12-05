"""Improved low-light methods on our own dark shots (team =love).
New: adaptive gamma (gamma chosen from the crop's mean luminance), denoise/gain order (NLM before vs after gamma),
and recognizer-confidence selection (per image, keep the candidate whose plate line RapidOCR reads most confidently;
no ground truth used). Baselines re-read from the cached crops so confidences are available.
Usage: python improve_lowlight_own.py <project_root_staged>"""
import sys, re
import numpy as np, cv2, pandas as pd
ROOT = sys.argv[1]; sys.path.insert(0, ROOT + "/src/preprocessing")
from classical_lowlight import enhance_lowlight
from rapidocr_onnxruntime import RapidOCR
ocr = RapidOCR()
def norm(s): return re.sub(r"[^A-Z0-9]", "", str(s).upper()).replace("O", "0").replace("I", "1")
def ed(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(c[-1] + 1, p[j] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]
def ocr_read(img):
    h = img.shape[0]
    if h < 96: img = cv2.resize(img, None, fx=96 / h, fy=96 / h, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(img); lines = []
    for box, t, s in (res or []):
        raw = re.sub(r"[^A-Z0-9]", "", t.upper())
        if raw: lines.append((raw, float(np.ptp(np.array(box)[:, 1])), float(s)))
    cand = [l for l in lines if 5 <= len(l[0]) <= 8 and sum(ch.isdigit() for ch in l[0]) >= 2]
    if cand: pick = max(cand, key=lambda l: l[1]); return norm(pick[0]), pick[2]
    if lines: pick = max(lines, key=lambda l: l[1]); return norm(pick[0]), 0.0
    return "", 0.0
def gamma_y(img, g):
    y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb); f = y[..., 0].astype(np.float32) / 255
    y[..., 0] = np.clip(255 * f ** g, 0, 255).astype(np.uint8); return cv2.cvtColor(y, cv2.COLOR_YCrCb2BGR)
def adaptive_gamma(img, target=0.40):
    mu = max(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() / 255, 1e-3)
    g = float(np.clip(np.log(target) / np.log(mu), 0.15, 1.0)); return gamma_y(img, g), g
def nlm(img, h=7): return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)

m = pd.read_csv("manifest.csv"); b = pd.read_csv("boxes_final.csv")
d = m.merge(b[["original", "x0", "y0", "x1", "y1", "box_quality"]], on="original")
d = d[d.condition.isin(["dark", "darkblur"]) & d.x0.notna()]
rows = []
for r in d.itertuples():
    img = cv2.imread("w3000/" + r.original.replace(".HEIC", ".png"))
    crop = img[int(r.y0):int(r.y1), int(r.x0):int(r.x1)]
    cands = {k: cv2.imread(f"crops/{r.original[:-5]}_{k}.png") for k in ["identity", "gamma", "clahe", "clahe_gamma", "zero_dce"]}
    ag, g = adaptive_gamma(crop)
    cands["adaptive_gamma"] = ag
    cands["gamma->nlm"] = nlm(cands["gamma"])
    cands["adaptive_gamma->nlm"] = nlm(ag)
    cands["nlm->adaptive_gamma"] = adaptive_gamma(nlm(crop, 3))[0]
    reads = {k: ocr_read(v) for k, v in cands.items()}
    pool_base = ["identity", "gamma", "clahe", "clahe_gamma", "zero_dce"]
    pool_new = pool_base + ["adaptive_gamma", "adaptive_gamma->nlm"]
    for name, pool in [("select(baselines)", pool_base), ("select(all)", pool_new)]:
        k = max(pool, key=lambda q: (reads[q][1], q == "identity"))
        reads[name] = reads[k]; cands[name] = cands[k]
    gt = norm(r.plate)
    for k, (p, c) in reads.items():
        rows.append(dict(original=r.original, car=r.car, plate=gt, condition=r.condition, box_quality=r.box_quality, mean_luma=r.mean_luma,
                         method=k, gamma_used=round(g, 3) if "adaptive" in k else "", prediction=p, confidence=round(c, 3),
                         exact=int(p == gt), edit_errors=ed(p, gt), gt_len=len(gt)))
        if k in ("adaptive_gamma", "adaptive_gamma->nlm", "gamma->nlm", "nlm->adaptive_gamma"):
            cv2.imwrite(f"crops/{r.original[:-5]}_{k.replace('->', '_then_')}.png", cands[k])
    print(r.original, round(g, 3), flush=True)
pd.DataFrame(rows).to_csv("own_lowlight_improved.csv", index=False)
