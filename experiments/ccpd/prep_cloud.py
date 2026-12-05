"""Build the crops/labels the final CCPD experiments need, from the extracted images (team =love).
Tight crops: bbox from the CCPD filename + 10% padding (same rule as src/prepare_ccpd.py crop_plate).
Margin crops: 60% padding, tight box recorded. Labels for the seed-253 sample come from results/metrics/baseline_official.csv;
extra validation images (deterministic hash selection, see extract_sel.py) get labels from their filenames."""
import os, cv2, pandas as pd
PROV = ["皖","沪","津","渝","冀","晋","蒙","辽","吉","黑","苏","浙","京","闽","赣","鲁","豫","鄂","湘","粤","桂","琼","川","贵","云","藏","陕","甘","青","宁","新","警","学","O"]
ADS = ['A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z','0','1','2','3','4','5','6','7','8','9','O']
def parse(name):
    f = name[:-4].split("-"); (x1, y1), (x2, y2) = [tuple(map(int, p.split("&"))) for p in f[2].split("_")]
    idx = list(map(int, f[4].split("_"))); plate6 = "".join(ADS[i] for i in idx[1:])
    return (x1, y1, x2, y2), plate6, int(f[5]), int(f[6])
def pad_crop(img, b, pad):
    h, w = img.shape[:2]; x1, y1, x2, y2 = b; bw, bh = x2 - x1, y2 - y1
    X1, Y1, X2, Y2 = max(0, int(x1 - pad * bw)), max(0, int(y1 - pad * bh)), min(w, int(x2 + pad * bw)), min(h, int(y2 + pad * bh))
    return img[Y1:Y2, X1:X2], (x1 - X1, y1 - Y1, x2 - X1, y2 - Y1)
OUT = "data"; base = pd.read_csv("/mnt/user-data/uploads/ece253-project/results/metrics/baseline_official.csv")
rows, val, mb = [], [], []
for r in base.itertuples():
    name = os.path.basename(r.crop_path); src = f"files/sample/{r.subset}/{name}"; img = cv2.imread(src)
    b, p6, br, bl = parse(name); assert p6 == r.ground_truth, (name, p6, r.ground_truth)
    t, _ = pad_crop(img, b, 0.10); m, mbox = pad_crop(img, b, 0.6)
    tp = f"{OUT}/crops_official/{r.subset}/{name}"; mp = f"{OUT}/crops_margin/{r.split}/{r.subset}/{name}"
    for p, x in ((tp, t), (mp, m)): os.makedirs(os.path.dirname(p), exist_ok=True); cv2.imwrite(p, x)
    rows.append(dict(subset=r.subset, split=r.split, crop_path=tp, plate_6=p6, brightness=br, blurriness=bl))
    mb.append(dict(split=r.split, subset=r.subset, name=name, margin_path=mp, bx0=mbox[0], by0=mbox[1], bx1=mbox[2], by1=mbox[3]))
for sub in os.listdir("files/valextra"):
    for name in sorted(os.listdir(f"files/valextra/{sub}")):
        img = cv2.imread(f"files/valextra/{sub}/{name}"); b, p6, br, bl = parse(name)
        t, _ = pad_crop(img, b, 0.10); m, mbox = pad_crop(img, b, 0.6)
        tp = f"{OUT}/crops_val/{sub}/{name}"; mp = f"{OUT}/crops_margin/val_extra/{sub}/{name}"
        for p, x in ((tp, t), (mp, m)): os.makedirs(os.path.dirname(p), exist_ok=True); cv2.imwrite(p, x)
        val.append(dict(subset=sub, split="val_extra", crop_path=tp, plate_6=p6, brightness=br, blurriness=bl))
        mb.append(dict(split="val_extra", subset=sub, name=name, margin_path=mp, bx0=mbox[0], by0=mbox[1], bx1=mbox[2], by1=mbox[3]))
pd.DataFrame(rows).to_csv(f"{OUT}/labels_official.csv", index=False); pd.DataFrame(val).to_csv(f"{OUT}/labels_val.csv", index=False)
pd.DataFrame(mb).to_csv(f"{OUT}/margin_boxes.csv", index=False)
print(len(rows), len(val), len(mb))
