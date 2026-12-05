"""CCPD real-blur final experiment (team =love). Usage: python ccpd_blur.py <project_root_staged> <data_dir> <subset> [<split>]
Margin crop (padding 0.6) resized so the plate is 188 px wide -> method -> plate box cut -> frozen LPRNet.
Methods: identity; Wiener / RL with PSF by min gradient L1/L2 (classical blind); DeblurGAN-v2; Wiener with PSF chosen by
LPRNet confidence (keeps the input if no PSF raises confidence; no ground truth); that + DeblurGAN-v2."""
import sys, os
import numpy as np, cv2, pandas as pd
from common import recognize, score, ROOT
sys.path.insert(0, ROOT + "/src/preprocessing")
from classical_deblur import motion_psf, wiener_deblur, rl_deblur
from learned_deblur import DeblurGANv2
DATA, SUBSET = sys.argv[2], sys.argv[3]; SPLIT = sys.argv[4] if len(sys.argv) > 4 else "test"
gan = DeblurGANv2(); LS, TH, K = [3, 5, 7, 9, 13, 17, 23, 31], [-10, 0, 10], 0.01
def l1l2(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); gx, gy = np.diff(g, axis=1), np.diff(g, axis=0)
    return (np.abs(gx).sum() + np.abs(gy).sum()) / (np.sqrt((gx ** 2).sum() + (gy ** 2).sum()) + 1e-6)
mb = pd.read_csv(f"{DATA}/margin_boxes.csv"); mb = mb[(mb.subset == SUBSET) & (mb.split.str.startswith(SPLIT))]
lab = pd.concat([pd.read_csv(f"{DATA}/labels_official.csv", dtype=str), pd.read_csv(f"{DATA}/labels_val.csv", dtype=str)])
lab["name"] = lab.crop_path.map(os.path.basename); lab = lab.drop_duplicates("name").set_index("name")
rows = []
for k, r in enumerate(mb.itertuples()):
    img = cv2.imread(os.path.join(DATA, r.margin_path.split("data/", 1)[1])); s = 188 / (r.bx1 - r.bx0)
    reg = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    b = [int(v * s) for v in (r.bx0, r.by0, r.bx1, r.by1)]; cut = lambda z: z[b[1]:b[3], b[0]:b[2]]
    out = {"identity": cut(reg)}
    best_nr, best_c = None, (recognize(cut(reg))[1], 0, 0, reg)
    for L in LS:
        for th in TH:
            w = wiener_deblur(reg, motion_psf(L, th), K=K); c = cut(w); v = l1l2(c)
            if best_nr is None or v < best_nr[0]: best_nr = (v, L, th, c)
            cf = recognize(c)[1]
            if cf > best_c[0]: best_c = (cf, L, th, w)
    out["wiener_nr"] = best_nr[3]; out["rl_nr"] = cut(rl_deblur(reg, motion_psf(best_nr[1], best_nr[2]), iterations=15))
    out["deblurgan"] = cut(gan.deblur(reg)); out["wiener_conf"] = cut(best_c[3]); out["wiener_conf+gan"] = cut(gan.deblur(best_c[3]))
    pl = lab.loc[r.name, "plate_6"]
    for m, x in out.items():
        pred, conf = recognize(x); ex, e = score(pred, pl)
        rows.append(dict(split=r.split, subset=SUBSET, name=r.name, blurriness=int(lab.loc[r.name, "blurriness"]), brightness=int(lab.loc[r.name, "brightness"]),
                         plate_6=pl, method=m, psf=(f"{best_c[1]},{best_c[2]}" if "conf" in m else (f"{best_nr[1]},{best_nr[2]}" if "_nr" in m else "")),
                         prediction=pred, confidence=round(conf, 4), exact=ex, edit_errors=e))
    if k % 50 == 0: print(k, flush=True)
pd.DataFrame(rows).to_csv(f"ccpd_blur_{SUBSET}_{SPLIT}.csv", index=False)
