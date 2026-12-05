"""Evaluate TD-CE (and the fine-tuned-LPRNet upper bound) on our CCPD test sample + validation set (team =love).
Same input path as ccpd_lowlight.py: tight crop -> 188x48 (INTER_AREA) -> 94x24 (cv2 default) -> [enhancer] -> LPRNet.
Usage: python eval_tdce.py <project_root> <data_dir> <out.csv> name=checkpoint.pt [name=checkpoint.pt ...]"""
import sys, os, numpy as np, cv2, pandas as pd, torch
sys.argv, ARGS = sys.argv[:4] + ["curve"], sys.argv[4:]
ROOT, DATA, OUTCSV = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv[2] = sys.argv[3] = "x"
from tdce import CurveNet, lprnet, to_lpr, CHARS, BLANK
torch.set_num_threads(2)
def ed(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(c[-1] + 1, p[j] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]
base = lprnet().eval(); models = {"identity": (None, base)}
for a in ARGS:
    name, ck = a.split("="); c = torch.load(ck, map_location="cpu", weights_only=False)
    if c["mode"] == "curve": e = CurveNet(); e.load_state_dict(c["state"]); models[name] = (e.eval(), base)
    else: m = lprnet(); m.load_state_dict(c["state"]); models[name] = (None, m.eval())
    print(name, "epoch", c["epoch"], "valid", round(c["valid"], 4))
lab = pd.concat([pd.read_csv(f"{DATA}/labels_official.csv", dtype=str), pd.read_csv(f"{DATA}/labels_val.csv", dtype=str)])
imgs = []
for r in lab.itertuples():
    im = cv2.imread(os.path.join(DATA, r.crop_path.split("data/", 1)[1]))
    imgs.append(cv2.resize(cv2.resize(im, (188, 48), interpolation=cv2.INTER_AREA), (94, 24)))
X = torch.from_numpy(np.stack(imgs).astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous()
rows = []
with torch.no_grad():
    for name, (e, m) in models.items():
        for i in range(0, len(X), 256):
            x = X[i:i + 256]; x = e(x)[0] if e is not None else x
            prob = torch.softmax(m(to_lpr(x)), 1); mx, idx = prob.max(1)
            for k in range(len(x)):
                r = lab.iloc[i + k]; s, prev, cf = [], None, []
                for t, j in enumerate(idx[k].tolist()):
                    if j != BLANK: cf.append(float(mx[k, t]))
                    if j != BLANK and j != prev: s.append(CHARS[j])
                    prev = j
                p = "".join(s); p6 = p[1:]
                rows.append(dict(split=r.split, subset=r.subset, name=os.path.basename(r.crop_path), brightness=int(r.brightness), method=name,
                                 prediction=p, confidence=round(float(np.mean(cf)) if cf else 0.0, 4), exact=int(len(p) == 7 and p6 == r.plate_6), edit_errors=ed(p6, r.plate_6)))
pd.DataFrame(rows).to_csv(OUTCSV, index=False); print("wrote", len(rows))
