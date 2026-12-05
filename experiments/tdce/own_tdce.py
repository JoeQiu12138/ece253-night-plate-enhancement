"""TD-CE on our own dark US-plate shots (team =love). Run from ds/ (manifest.csv, boxes_final.csv, w3000/).
The curve maps are estimated on the crop downscaled to 94x24 (the size TD-CE was trained at) and bilinearly upsampled
to the full crop, then applied there (Zero-DCE++-style), so RapidOCR still sees a full-resolution crop.
Usage: python own_tdce.py <project_root> <tdce_dir> <checkpoint.pt>"""
import sys, re, numpy as np, cv2, pandas as pd, torch, torch.nn.functional as F
ROOT, TD, CK = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, TD); sys.argv = [sys.argv[0], ROOT, "x", "x"]
from tdce import CurveNet
exec(open("improve_lowlight_own.py").read().split("m = pd.read_csv")[0].split("ocr = RapidOCR()")[1])  # ocr helpers
from rapidocr_onnxruntime import RapidOCR
ocr = RapidOCR()
c = torch.load(CK, map_location="cpu", weights_only=False); net = CurveNet(); net.load_state_dict(c["state"]); net.eval()

@torch.no_grad()
def tdce(img):
    small = cv2.resize(img, (94, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    a = net.curves(torch.from_numpy(small).permute(2, 0, 1)[None])
    a = F.interpolate(a, size=img.shape[:2], mode="bilinear", align_corners=False)
    x = torch.from_numpy(img.astype(np.float32) / 255).permute(2, 0, 1)[None]
    return (net.apply(x, a)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

m = pd.read_csv("manifest.csv"); b = pd.read_csv("boxes_final.csv")
d = m.merge(b[["original", "x0", "y0", "x1", "y1", "box_quality"]], on="original")
d = d[d.condition.isin(["dark", "darkblur"]) & d.x0.notna()]
rows = []
for r in d.itertuples():
    img = cv2.imread("w3000/" + r.original.replace(".HEIC", ".png")); crop = img[int(r.y0):int(r.y1), int(r.x0):int(r.x1)]
    luma = cv2.cvtColor(cv2.resize(crop, (188, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).mean()
    ag = adaptive_gamma(crop)[0]; agn = nlm(ag)
    cands = {"identity": crop, "tdce": tdce(crop), "adaptive_gamma->tdce": tdce(ag), "adaptive_gamma->nlm": agn,
             "adaptive_gamma->nlm->tdce": tdce(agn)}
    for k, v in cands.items():
        p, cf = ocr_read(v); gt = norm(r.plate)
        rows.append(dict(original=r.original, condition=r.condition, box_quality=r.box_quality, crop_luma=round(luma, 2), method=k,
                         prediction=p, confidence=round(cf, 3), exact=int(p == gt), edit_errors=ed(p, gt), gt_len=len(gt)))
        if k != "identity": cv2.imwrite(f"crops/{r.original[:-5]}_{k.replace('->', '_then_')}.png", v)
    print(r.original, flush=True)
pd.DataFrame(rows).to_csv("own_tdce.csv", index=False)
o = pd.DataFrame(rows)
print(o.pivot_table(index="condition", columns="method", values="exact", aggfunc="mean").round(3).to_string())
