"""Combined artifacts on own dark+blur shots (team =love): which order works best?
E = low-light enhancement (gamma 0.6 on luminance, best on own dark shots; Zero-DCE as second option),
D = deblurring (Wiener with recognizer-confidence PSF search, or DeblurGAN-v2).
Pipelines: identity, E, D, E->D, D->E. Confidence for the PSF search is always measured on the final (bright) output.
Usage: python combined.py <project_root_staged>"""
import sys, re
import numpy as np, cv2, pandas as pd
ROOT = sys.argv[1]
sys.path.insert(0, ROOT + "/src/preprocessing")
from classical_deblur import motion_psf, wiener_deblur
from classical_lowlight import enhance_lowlight
from learned_lowlight import ZeroDCE
from learned_deblur import DeblurGANv2
from rapidocr_onnxruntime import RapidOCR
ocr = RapidOCR(); gan = DeblurGANv2(); zd = ZeroDCE()
LS, TH, K = [9, 15, 25, 39, 59], [0], 0.01
ENH = {"gamma": lambda x: enhance_lowlight(x, "gamma"), "zdce": lambda x: zd.enhance(x)}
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
def wiener_search(reg, cut, post=lambda z: z):
    best = (ocr_read(cut(post(reg)))[1], reg)
    for L in LS:
        for th in TH:
            w = wiener_deblur(reg, motion_psf(L, th), K=K); c = ocr_read(cut(post(w)))[1]
            if c > best[0]: best = (c, w)
    return best[1]

m = pd.read_csv("manifest.csv"); b = pd.read_csv("boxes_final.csv")
d = m.merge(b[["original", "x0", "y0", "x1", "y1", "box_quality"]], on="original")
d = d[(d.condition == "darkblur") & d.x0.notna()]
rows = []
for r in d.itertuples():
    img = cv2.imread("w3000/" + r.original.replace(".HEIC", ".png")); H, W = img.shape[:2]
    x0, y0, x1, y1 = map(int, (r.x0, r.y0, r.x1, r.y1)); bw, bh = x1 - x0, y1 - y0
    X0, Y0, X1, Y1 = max(0, x0 - bw), max(0, y0 - bh // 2), min(W, x1 + bw), min(H, y1 + bh // 2)
    s = 320 / bw; reg = cv2.resize(img[Y0:Y1, X0:X1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    bx0, by0 = int((x0 - X0) * s), int((y0 - Y0) * s); bx1, by1 = bx0 + int(bw * s), by0 + int(bh * s)
    cut = lambda z: z[by0:by1, bx0:bx1]
    out = {"identity": cut(reg)}
    for en, E in ENH.items():
        e = E(reg)
        out[f"E({en})"] = cut(e)
        out[f"E({en})->gan"] = cut(gan.deblur(e))
        out[f"gan->E({en})"] = cut(E(gan.deblur(reg)))
        if en == "gamma":  # the PSF search is the slow part; run it with the best enhancer only
            out[f"E({en})->wiener"] = cut(wiener_search(e, cut))
            out[f"wiener->E({en})"] = cut(E(wiener_search(reg, cut, post=E)))
    out["wiener only"] = cut(wiener_search(reg, cut)); out["gan only"] = cut(gan.deblur(reg))
    gt = norm(r.plate)
    for meth, x in out.items():
        cv2.imwrite(f"crops_comb/{r.original[:-5]}_{meth.replace('>', '').replace('(', '_').replace(')', '')}.png", x)
        p, conf = ocr_read(x)
        rows.append(dict(original=r.original, car=r.car, plate=gt, level=r.level, box_quality=r.box_quality, mean_luma=r.mean_luma,
                         pipeline=meth, prediction=p, confidence=round(conf, 3), exact=int(p == gt), edit_errors=ed(p, gt), gt_len=len(gt)))
    print(r.original, flush=True)
pd.DataFrame(rows).to_csv("own_combined.csv", index=False)
