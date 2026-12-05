"""Own-data baseline (team =love): plate crops from boxes.csv -> preprocessing -> frozen recognizers.
Recognizers: LPRNet (CCPD-trained, project weights) and RapidOCR (general PP-OCR text recognizer).
Scoring: plate string normalized to [A-Z0-9], O->0, I->1; exact match and CER.
Usage: python baseline.py <project_root_staged>"""
import sys, re, difflib
import numpy as np, cv2, pandas as pd, torch
ROOT = sys.argv[1]
sys.path.insert(0, ROOT + "/src/preprocessing"); sys.path.insert(0, ROOT + "/third_party/lprnet")
from classical_lowlight import enhance_lowlight
from learned_lowlight import ZeroDCE
from model.LPRNet import build_lprnet
from rapidocr_onnxruntime import RapidOCR

CHARS = ['京','沪','津','渝','冀','晋','蒙','辽','吉','黑','苏','浙','皖','闽','赣','鲁','豫','鄂','湘','粤','桂','琼','川','贵','云','藏','陕','甘','青','宁','新',
         '0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z','I','O','-']
lpr = build_lprnet(lpr_max_len=8, phase=False, class_num=len(CHARS), dropout_rate=0)
lpr.load_state_dict(torch.load(ROOT + "/third_party/lprnet/weights/Final_LPRNet_model.pth", map_location="cpu", weights_only=True)); lpr.eval()
zdce = ZeroDCE(); ocr = RapidOCR()

def norm(s): return re.sub(r"[^A-Z0-9]", "", str(s).upper()).replace("O", "0").replace("I", "1")
def ed(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(c[-1] + 1, p[j] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]

@torch.inference_mode()
def read_lpr(img):
    x = (cv2.resize(img, (94, 24)).astype(np.float32) - 127.5) * 0.0078125
    idx = lpr(torch.from_numpy(np.transpose(x, (2, 0, 1)).copy()).unsqueeze(0)).argmax(1)[0].tolist()
    out, prev = [], None
    for i in idx:
        if i != len(CHARS) - 1 and i != prev: out.append(CHARS[i])
        prev = i
    return "".join(c for c in out if c.isascii())

def read_ocr(img):
    h = img.shape[0]
    if h < 96: img = cv2.resize(img, None, fx=96 / h, fy=96 / h, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(img)
    cands = [norm(t) for _, t, _ in (res or [])]
    cands = [c for c in cands if c and "CAL1F0RN1A" not in c]
    plate_like = [c for c in cands if 5 <= len(c) <= 8 and re.search(r"\d", c)]
    if plate_like: return max(plate_like, key=len)
    return max(cands, key=len) if cands else ""

METHODS = {"identity": lambda x: x, "gamma": lambda x: enhance_lowlight(x, "gamma"), "clahe": lambda x: enhance_lowlight(x, "clahe"),
           "clahe_gamma": lambda x: enhance_lowlight(x, "clahe_gamma"), "zero_dce": lambda x: zdce.enhance(x)}
m = pd.read_csv("manifest.csv"); b = pd.read_csv("boxes_final.csv")
d = m.merge(b[["original", "x0", "y0", "x1", "y1"]], on="original").dropna(subset=["x0"])
d = d[d.plate != "unknown"]
rows = []
for r in d.itertuples():
    img = cv2.imread("w3000/" + r.original.replace(".HEIC", ".png"))
    crop = img[int(r.y0):int(r.y1), int(r.x0):int(r.x1)]
    gt = norm(r.plate)
    methods = list(METHODS) if r.condition in ("dark", "darkblur") else ["identity"]
    for meth in methods:
        x = METHODS[meth](crop)
        if meth == "identity" or r.condition in ("dark", "darkblur"):
            cv2.imwrite(f"crops/{r.original[:-5]}_{meth}.png", x)
        for rec, fn in (("lprnet", read_lpr), ("rapidocr", read_ocr)):
            p = norm(fn(x))
            rows.append(dict(original=r.original, car=r.car, plate=gt, condition=r.condition, level=r.level, mean_luma=r.mean_luma,
                             method=meth, recognizer=rec, prediction=p, exact=int(p == gt), edit_errors=ed(p, gt), gt_len=len(gt)))
    print(r.original, r.condition, flush=True)
out = pd.DataFrame(rows); out.to_csv("own_baseline.csv", index=False)
