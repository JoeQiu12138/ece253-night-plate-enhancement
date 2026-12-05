"""CCPD low-light final experiment (team =love). Usage: python ccpd_lowlight.py <project_root_staged> <data_dir> [shard nshards]
All methods run on the plate crop resized to 188x48 (2x the LPRNet input).
Candidates per crop: identity, gamma, CLAHE, CLAHE+gamma, Zero-DCE, adaptive gamma, adaptive gamma -> NLM.
Derived (decided without ground truth): confidence selection over all candidates; brightness gate (enhance only if
CCPD brightness < tau; tau and the enhancer chosen on the validation set only)."""
import sys, csv, os
import numpy as np, cv2, pandas as pd
from common import recognize, score, enhance_lowlight, adaptive_gamma, nlm, ROOT
sys.path.insert(0, ROOT + "/src/preprocessing")
from learned_lowlight import ZeroDCE
DATA = sys.argv[2]; zd = ZeroDCE()
SH, NS = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)  # shard index / count
C = {"identity": lambda x: x, "gamma": lambda x: enhance_lowlight(x, "gamma"), "clahe": lambda x: enhance_lowlight(x, "clahe"),
     "clahe_gamma": lambda x: enhance_lowlight(x, "clahe_gamma"), "zero_dce": lambda x: zd.enhance(x),
     "adaptive_gamma": adaptive_gamma, "adaptive_gamma->nlm": lambda x: nlm(adaptive_gamma(x))}
labels = pd.concat([pd.read_csv(f"{DATA}/labels_official.csv", dtype=str), pd.read_csv(f"{DATA}/labels_val.csv", dtype=str)])
rows = []
for k, r in enumerate(labels.itertuples()):
    if k % NS != SH: continue
    img = cv2.imread(os.path.join(DATA, r.crop_path.split("data/", 1)[1]))
    img = cv2.resize(img, (188, 48), interpolation=cv2.INTER_AREA)  # common working size (2x the LPRNet input) for every method
    for name, f in C.items():
        pred, conf = recognize(f(img)); ex, e = score(pred, r.plate_6)
        rows.append(dict(split=r.split, subset=r.subset, name=os.path.basename(r.crop_path), brightness=int(r.brightness),
                         blurriness=int(r.blurriness), plate_6=r.plate_6, method=name, prediction=pred, confidence=round(conf, 4), exact=ex, edit_errors=e))
    if k % 200 == 0: print(k, flush=True)
pd.DataFrame(rows).to_csv(f"ccpd_lowlight_candidates_{SH}.csv", index=False)
