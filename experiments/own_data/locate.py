"""Semi-automatic plate boxes for our own photos (team =love).
1) RapidOCR on the image (raw, then display-stretched variants) -> text box that matches the car's plate string.
2) Fallback: multi-scale template matching with the car's reference plate crop on stretched gradient images.
Box = character box expanded to plate size. Output: boxes.csv (x0,y0,x1,y1 in 3000px working images, method)."""
import csv, difflib, re
import numpy as np, cv2, pandas as pd
from rapidocr_onnxruntime import RapidOCR
ocr = RapidOCR()
m = pd.read_csv("manifest.csv")

def norm(s): return re.sub(r"[^A-Z0-9]", "", s.upper()).replace("O", "0").replace("I", "1")
def stretch(img, g=0.6):
    f = img.astype(np.float32); hi = max(np.percentile(f, 99.5), 1)
    return (np.clip(f / hi, 0, 1) ** g * 255).astype(np.uint8)
def clahe(img):
    y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb); y[..., 0] = cv2.createCLAHE(3.0, (8, 8)).apply(y[..., 0])
    return cv2.cvtColor(y, cv2.COLOR_YCrCb2BGR)

def find_text(img, gt, thr):
    best = None
    for variant in (lambda x: x, stretch, lambda x: clahe(stretch(x, 0.5))):
        v = variant(img)
        for scale in (0.6, 1.0):
            vv = cv2.resize(v, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else v
            res, _ = ocr(vv)
            for box, text, score in (res or []):
                t = norm(text)
                if len(t) < 3: continue
                r = difflib.SequenceMatcher(None, t, gt).ratio()
                if r >= thr and (best is None or r > best[0]):
                    best = (r, np.array(box, np.float32) / scale, text)
            if best and best[0] >= 0.85: return best
    return best

def char_to_plate(box, W, H):
    x0, y0 = box[:, 0].min(), box[:, 1].min(); x1, y1 = box[:, 0].max(), box[:, 1].max()
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    pw, ph = w * 1.35, max(h * 2.3, w * 1.35 / 2.4)
    cy -= 0.12 * ph  # characters sit in the lower-middle of a CA plate
    return [int(max(0, cx - pw / 2)), int(max(0, cy - ph / 2)), int(min(W, cx + pw / 2)), int(min(H, cy + ph / 2))]

def grad(img):
    g = cv2.cvtColor(stretch(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 2)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

rows, refcrop = [], {}
order = {"ref": 0, "dark": 1, "blur": 2, "darkblur": 3}
m["o"] = m.condition.map(order)
for r in m.sort_values(["car", "o", "original"]).itertuples():
    img = cv2.imread("w3000/" + r.original.replace(".HEIC", ".png")); H, W = img.shape[:2]
    gt = norm(r.plate) if r.plate != "unknown" else None
    box, how, txt, score = None, "", "", 0
    if gt:
        hit = find_text(img, gt, 0.85 if r.condition == "ref" else 0.5)
        if hit:
            box, how, txt, score = char_to_plate(hit[1], W, H), "ocr", hit[2], round(hit[0], 2)
    if box is None and r.car in refcrop:
        tpl = grad(refcrop[r.car]); G = grad(img); best = None
        for s in np.linspace(0.6, 1.6, 21):
            t = cv2.resize(tpl, None, fx=s, fy=s)
            if t.shape[0] >= G.shape[0] or t.shape[1] >= G.shape[1]: continue
            res = cv2.matchTemplate(G, t, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(res)
            if best is None or mv > best[0]: best = (mv, ml, t.shape)
        if best:
            (mv, (x, y), (th, tw)) = best; box, how, score = [x, y, x + tw, y + th], "template", round(float(mv), 2)
    if box and r.condition == "ref" and r.car not in refcrop:
        refcrop[r.car] = img[box[1]:box[3], box[0]:box[2]].copy()
    rows.append(dict(original=r.original, car=r.car, condition=r.condition, x0=box[0] if box else "", y0=box[1] if box else "",
                     x1=box[2] if box else "", y1=box[3] if box else "", how=how or "none", score=score, ocr_text=txt))
    print(r.original, r.car, r.condition, how or "none", score, txt, flush=True)
pd.DataFrame(rows).to_csv("boxes.csv", index=False)
