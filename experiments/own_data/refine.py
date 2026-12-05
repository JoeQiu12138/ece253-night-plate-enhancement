"""Refine non-OCR boxes: match the car's reference plate crop, horizontally blurred by several lengths,
against the (stretched) image inside a window around the propagated box. Normalized grayscale correlation."""
import numpy as np, cv2, pandas as pd
p = pd.read_csv("boxes_prop.csv"); m = pd.read_csv("manifest.csv")
refs = {}
for r in p[(p.how == "ocr") & (p.condition == "ref")].itertuples():
    if r.car in refs: continue
    img = cv2.imread("w3000/" + r.original.replace(".HEIC", ".png"), 0)
    refs[r.car] = img[int(r.y0):int(r.y1), int(r.x0):int(r.x1)].astype(np.float32)
def stretch(g):
    hi = max(np.percentile(g, 99.5), 1); return np.clip(g / hi, 0, 1) ** 0.6 * 255
out = []
for r in p.itertuples():
    row = dict(original=r.original, car=r.car, condition=r.condition, x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1, how=r.how, score="")
    if r.how.startswith("prop") and r.car in refs:
        g = cv2.imread("w3000/" + r.original.replace(".HEIC", ".png"), 0).astype(np.float32); H, W = g.shape
        bw, bh = r.x1 - r.x0, r.y1 - r.y0; cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        X0, X1 = int(max(0, cx - 2.2 * bw)), int(min(W, cx + 2.2 * bw)); Y0, Y1 = int(max(0, cy - 2.2 * bh)), int(min(H, cy + 2.2 * bh))
        win = stretch(g[Y0:Y1, X0:X1]); win = cv2.GaussianBlur(win, (0, 0), 1.5)
        best = None; ref = refs[r.car]
        for s in np.linspace(0.6, 1.5, 10):
            t0 = cv2.resize(ref, None, fx=s, fy=s)
            for L in ([1, 15, 31, 61, 91] if "blur" in r.condition else [1]):
                k = np.ones((1, L), np.float32) / L
                t = cv2.filter2D(np.pad(t0, ((0, 0), (L, L)), mode="edge"), -1, k)  # widen: blur smears the plate sideways
                t = stretch(t)
                if t.shape[0] >= win.shape[0] or t.shape[1] >= win.shape[1]: continue
                res = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(res)
                if best is None or mv > best[0]: best = (mv, ml, t.shape)
        if best and best[0] > 0.25:
            mv, (x, y), (th, tw) = best
            row.update(x0=X0 + x, y0=Y0 + y, x1=X0 + x + tw, y1=Y0 + y + th, how="match", score=round(float(mv), 2))
        else:
            row.update(how="estimated", score=round(float(best[0]), 2) if best else "")
    out.append(row)
o = pd.DataFrame(out); o.to_csv("boxes_ref.csv", index=False); print(o.how.value_counts())
