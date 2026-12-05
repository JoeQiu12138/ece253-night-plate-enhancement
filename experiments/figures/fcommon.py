"""Shared helpers for the final-presentation figures (team =love)."""
import os, re, sys, numpy as np, cv2, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = f"{HERE}/proj"; PACK = f"{HERE}/pack"
OWN = "/mnt/user-data/outputs/own_data_v2"; CCPD = "/mnt/user-data/outputs/ccpd_final/results"
sys.path.insert(0, ROOT + "/src/preprocessing")
from classical_lowlight import enhance_lowlight
from classical_deblur import motion_psf, wiener_deblur, rl_deblur
OUTS = {"slides": f"{HERE}/figs/slides", "internal": f"{HERE}/figs/internal_unmasked"}
for p in OUTS.values(): os.makedirs(p, exist_ok=True)
cv2.setNumThreads(2)

man = pd.read_csv("/mnt/user-data/outputs/253project/manifest.csv")
idx = pd.concat([pd.read_csv(f"{PACK}/own/index_60.csv"), pd.read_csv(f"{PACK}/own/index_131.csv")]).drop_duplicates("original").set_index("original")
info = man.set_index("original").join(idx[["X0", "Y0", "bx0", "by0", "bx1", "by1", "box_quality", "W", "H"]])

def region(orig):
    ext = "png" if info.loc[orig, "condition"] in ("dark", "darkblur") else "jpg"
    r = info.loc[orig]; return cv2.imread(f"{PACK}/own/region/{orig[:-5]}.{ext}"), tuple(int(r[k]) for k in ("bx0", "by0", "bx1", "by1"))
def frame(orig):
    ext = "png" if info.loc[orig, "condition"] in ("dark", "darkblur") else "jpg"
    return cv2.imread(f"{PACK}/own/frame/{orig[:-5]}.{ext}")

# ---------- recognizer (same rule as the experiments) ----------
_ocr = None
def norm(s): return re.sub(r"[^A-Z0-9]", "", str(s).upper()).replace("O", "0").replace("I", "1")
def ocr_read(img):
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR; _ocr = RapidOCR()
    h = img.shape[0]
    if h < 96: img = cv2.resize(img, None, fx=96 / h, fy=96 / h, interpolation=cv2.INTER_CUBIC)
    res, _ = _ocr(img); lines = []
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
    return gamma_y(img, float(np.clip(np.log(target) / np.log(mu), 0.15, 1.0)))
def nlm(img, h=7): return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)

_zd = _gan = None
def zdce(img):
    global _zd
    if _zd is None:
        from learned_lowlight import ZeroDCE; _zd = ZeroDCE()
    return _zd.enhance(img)
def gan(img):
    global _gan
    if _gan is None:
        from learned_deblur import DeblurGANv2; _gan = DeblurGANv2()
    return _gan.deblur(img)

# ---------- privacy mask (strangers' cars): cover the middle characters ----------
def mask_box(img, box):
    """Pixelate the middle three characters (keeps the region's brightness/contrast visible, hides the identity)."""
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0; out = img.copy()
    a, b, c, d = int(x0 + 0.33 * w), int(y0 + 0.20 * h), int(x0 + 0.69 * w), int(y0 + 0.90 * h)
    if c - a < 2 or d - b < 2: return out
    blk = max(2, int(0.16 * h)); r = out[b:d, a:c]
    small = cv2.resize(r, (max(1, (c - a) // blk), max(1, (d - b) // blk)), interpolation=cv2.INTER_AREA)
    out[b:d, a:c] = cv2.resize(small, (c - a, d - b), interpolation=cv2.INTER_NEAREST); return out
def mask_text(p): return p if len(p) < 5 else p[:2] + "···" + p[-2:]

def tile(img, box, pad=0.12, H=120):
    """Plate box plus a small margin, resized to height H. Returns the tile and the box inside it."""
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    X0, Y0 = max(0, int(x0 - pad * w)), max(0, int(y0 - pad * h)); X1, Y1 = min(img.shape[1], int(x1 + pad * w)), min(img.shape[0], int(y1 + pad * h))
    c = img[Y0:Y1, X0:X1]; s = H / c.shape[0]
    return cv2.resize(c, (int(c.shape[1] * s), H), interpolation=cv2.INTER_AREA), tuple(int(v * s) for v in (x0 - X0, y0 - Y0, x1 - X0, y1 - Y0))

INK, OK, BAD = "#222222", "#1b64be", "#8a8a8a"
def grid(rows, cols, path_name, title=None, row_labels=None, ocr_rows=None, gt=None, note=None):
    """rows: list of lists of (tile_img, tile_box); ocr_rows: list of lists of prediction strings; gt: list of plate strings.
    Writes a masked (slides) and an unmasked (internal) version."""
    for kind, out in OUTS.items():
        R, C = len(rows), len(cols); wr = rows[0][0][0].shape[1] / rows[0][0][0].shape[0]
        fig, axs = plt.subplots(R, C, figsize=(C * 1.25 * wr * 0.95 + 0.9, R * 1.45 + (0.55 if title else 0.25)), dpi=200, squeeze=False)
        for i, row in enumerate(rows):
            for j, (im, bx) in enumerate(row):
                ax = axs[i, j]; show = mask_box(im, bx) if kind == "slides" else im
                ax.imshow(cv2.cvtColor(show, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
                if ocr_rows is not None:
                    p = ocr_rows[i][j]; ok = p == gt[i]; txt = (mask_text(p) if kind == "slides" else p) or "(no read)"
                    ax.set_xlabel(("✓ " if ok else "✗ ") + txt, fontsize=8, color=OK if ok else BAD, labelpad=2)
                if i == 0: ax.set_title(cols[j], fontsize=9, color=INK, pad=4)
            if row_labels: axs[i, 0].set_ylabel(row_labels[i], fontsize=7, rotation=0, ha="right", va="center", color="#555555", labelpad=6)
        if title: fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
        if note: fig.text(0.01, 0.005, note, fontsize=7, color="#666666", ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.02 if note else 0, 1, 0.96 if title else 1)); fig.savefig(f"{out}/{path_name}.png", bbox_inches="tight", pad_inches=0.12); plt.close(fig)
