"""Re-read saved crops with RapidOCR using a GT-free plate-line rule:
candidates = lines whose raw text has >=2 digits and 5-8 alphanumerics; pick the tallest. Fallback: tallest line."""
import re, cv2, numpy as np, pandas as pd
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
def read_ocr(img):
    h = img.shape[0]
    if h < 96: img = cv2.resize(img, None, fx=96 / h, fy=96 / h, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(img); lines = []
    for box, t, s in (res or []):
        raw = re.sub(r"[^A-Z0-9]", "", t.upper()); bh = np.ptp(np.array(box)[:, 1])
        if raw: lines.append((raw, bh))
    cand = [l for l in lines if 5 <= len(l[0]) <= 8 and sum(ch.isdigit() for ch in l[0]) >= 2]
    pick = max(cand, key=lambda l: l[1]) if cand else (max(lines, key=lambda l: l[1]) if lines else ("", 0))
    return norm(pick[0])
d = pd.read_csv("own_baseline.csv")
o = d[d.recognizer == "rapidocr"].copy()
cache = {}
for i, r in o.iterrows():
    k = f"crops/{r.original[:-5]}_{r.method}.png"
    if k not in cache: cache[k] = read_ocr(cv2.imread(k))
    p = cache[k]; o.loc[i, "prediction"] = p; o.loc[i, "exact"] = int(p == r.plate); o.loc[i, "edit_errors"] = ed(p, r.plate)
d = pd.concat([d[d.recognizer != "rapidocr"], o]); d.to_csv("own_baseline.csv", index=False); print(len(cache))
