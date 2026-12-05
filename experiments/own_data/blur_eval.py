"""Own-data motion-blur study (team =love).
Plate region with margin -> resized so the plate box is 320 px wide -> method -> crop back to the box -> RapidOCR.
Methods: identity; Wiener / RL with PSF chosen by a classical no-reference criterion (min gradient L1/L2, Krishnan et al.);
DeblurGAN-v2 (blind); Wiener with PSF chosen by recognizer confidence (proposed, ground-truth free); proposed + DeblurGAN cascade.
Usage: python blur_eval.py <project_root_staged> <condition>"""
import sys, re
import numpy as np, cv2, pandas as pd
ROOT, COND = sys.argv[1], sys.argv[2]
sys.path.insert(0, ROOT + "/src/preprocessing")
from classical_deblur import motion_psf, wiener_deblur, rl_deblur
from learned_deblur import DeblurGANv2
from rapidocr_onnxruntime import RapidOCR
ocr = RapidOCR(); gan = DeblurGANv2()
LS, TH, K = [7, 11, 15, 21, 29, 39, 51, 65], [-6, 0, 6], 0.01

def norm(s): return re.sub(r"[^A-Z0-9]", "", str(s).upper()).replace("O", "0").replace("I", "1")
def ed(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(c[-1] + 1, p[j] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]
def ocr_read(img):
    """GT-free plate line: tallest line with 5-8 alphanumerics and >=2 digits; returns (text, confidence)."""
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
def l1l2(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = np.diff(g, axis=1), np.diff(g, axis=0)
    return (np.abs(gx).sum() + np.abs(gy).sum()) / (np.sqrt((gx ** 2).sum() + (gy ** 2).sum()) + 1e-6)

m = pd.read_csv("manifest.csv"); b = pd.read_csv("boxes_final.csv")
d = m.merge(b[["original", "x0", "y0", "x1", "y1", "box_quality"]], on="original")
d = d[(d.condition == COND) & d.x0.notna()]
rows = []
for r in d.itertuples():
    img = cv2.imread("w3000/" + r.original.replace(".HEIC", ".png")); H, W = img.shape[:2]
    x0, y0, x1, y1 = map(int, (r.x0, r.y0, r.x1, r.y1)); bw, bh = x1 - x0, y1 - y0
    X0, Y0, X1, Y1 = max(0, x0 - bw), max(0, y0 - bh // 2), min(W, x1 + bw), min(H, y1 + bh // 2)
    s = 320 / bw; reg = cv2.resize(img[Y0:Y1, X0:X1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    bx0, by0 = int((x0 - X0) * s), int((y0 - Y0) * s); bx1, by1 = bx0 + int(bw * s), by0 + int(bh * s)
    cut = lambda z: z[by0:by1, bx0:bx1]
    out, info = {"identity": cut(reg)}, {}
    best_nr = None
    t0, c0 = ocr_read(cut(reg)); best_rec = (c0, 0, 0, reg)  # L=0: keep the input if no PSF raises confidence
    for L in LS:
        for th in TH:
            w = wiener_deblur(reg, motion_psf(L, th), K=K); c = cut(w)
            v = l1l2(c)
            if best_nr is None or v < best_nr[0]: best_nr = (v, L, th, c)
            txt, conf = ocr_read(c)
            if conf > best_rec[0]: best_rec = (conf, L, th, w)
    out["wiener_nr"] = best_nr[3]; info["wiener_nr"] = f"L={best_nr[1]},th={best_nr[2]}"
    out["rl_nr"] = cut(rl_deblur(reg, motion_psf(best_nr[1], best_nr[2]), iterations=15)); info["rl_nr"] = info["wiener_nr"]
    out["deblurgan"] = cut(gan.deblur(reg))
    out["wiener_rec"] = cut(best_rec[3]); info["wiener_rec"] = f"L={best_rec[1]},th={best_rec[2]}"
    out["wiener_rec_gan"] = cut(gan.deblur(best_rec[3])); info["wiener_rec_gan"] = info["wiener_rec"]
    gt = norm(r.plate)
    for meth, x in out.items():
        cv2.imwrite(f"crops_blur/{r.original[:-5]}_{meth}.png", x)
        p, conf = ocr_read(x)
        rows.append(dict(original=r.original, car=r.car, plate=gt, condition=r.condition, level=r.level, box_quality=r.box_quality,
                         method=meth, psf=info.get(meth, ""), recognizer="rapidocr", prediction=p, confidence=round(conf, 3),
                         exact=int(p == gt), edit_errors=ed(p, gt), gt_len=len(gt)))
    print(r.original, info, flush=True)
pd.DataFrame(rows).to_csv(f"own_{COND}_methods.csv", index=False)
