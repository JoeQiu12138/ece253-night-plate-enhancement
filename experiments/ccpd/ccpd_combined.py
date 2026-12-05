"""CCPD-Challenge combined artifacts (team =love). Usage: python ccpd_combined.py <project_root_staged> <data_dir> [n_shards shard]
Margin crops of the 300 Challenge test images (mixed dark / blur / tilt / weather). E = enhancement, D = deblurring.
Pipelines: identity, E, D, E->D, D->E with E in {gamma, adaptive gamma->NLM} and D in {Wiener (LPRNet-confidence PSF), DeblurGAN-v2};
plus select(conf): per image the pipeline output with the highest LPRNet confidence (ground-truth free)."""
import sys, os
import numpy as np, cv2, pandas as pd
from common import recognize, score, enhance_lowlight, adaptive_gamma, nlm, ROOT
sys.path.insert(0, ROOT + "/src/preprocessing")
from classical_deblur import motion_psf, wiener_deblur
from learned_deblur import DeblurGANv2
DATA = sys.argv[2]; gan = DeblurGANv2(); LS, TH, K = [3, 5, 9, 13, 17, 23], [0], 0.01
E = {"gamma": lambda x: enhance_lowlight(x, "gamma"), "agnlm": lambda x: nlm(adaptive_gamma(x))}
mb = pd.read_csv(f"{DATA}/margin_boxes.csv"); mb = mb[(mb.subset == "ccpd_challenge") & (mb.split == "test")]
lab = pd.read_csv(f"{DATA}/labels_official.csv", dtype=str); lab["name"] = lab.crop_path.map(os.path.basename); lab = lab[lab.subset == "ccpd_challenge"].set_index("name")
NS, SH = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1, 0)
OUTF = "ccpd_combined_challenge.csv" if NS == 1 else f"ccpd_combined_challenge_{SH}.csv"
rows = []
for k, r in enumerate(mb.itertuples()):
    if k % NS != SH: continue
    img = cv2.imread(os.path.join(DATA, r.margin_path.split("data/", 1)[1])); s = 188 / (r.bx1 - r.bx0)
    reg = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    b = [int(v * s) for v in (r.bx0, r.by0, r.bx1, r.by1)]; cut = lambda z: z[b[1]:b[3], b[0]:b[2]]
    def wsearch(z, post=lambda q: q):
        best = (recognize(cut(post(z)))[1], z)
        for L in LS:
            for th in TH:
                w = wiener_deblur(z, motion_psf(L, th), K=K); c = recognize(cut(post(w)))[1]
                if c > best[0]: best = (c, w)
        return best[1]
    out = {"identity": cut(reg), "wiener": cut(wsearch(reg)), "gan": cut(gan.deblur(reg))}
    for en, f in E.items():
        e = f(reg); out[f"E({en})"] = cut(e)
        out[f"E({en})->wiener"] = cut(wsearch(e)); out[f"E({en})->gan"] = cut(gan.deblur(e))
        out[f"wiener->E({en})"] = cut(f(wsearch(reg, post=f))); out[f"gan->E({en})"] = cut(f(gan.deblur(reg)))
    reads = {m: recognize(x) for m, x in out.items()}
    sel = max(reads, key=lambda m: (reads[m][1], m == "identity")); reads["select(conf)"] = reads[sel]
    pl = lab.loc[r.name, "plate_6"]
    for m, (pred, conf) in reads.items():
        ex, e_ = score(pred, pl)
        rows.append(dict(name=r.name, brightness=int(lab.loc[r.name, "brightness"]), blurriness=int(lab.loc[r.name, "blurriness"]), plate_6=pl,
                         pipeline=m, chosen=(sel if m == "select(conf)" else ""), prediction=pred, confidence=round(conf, 4), exact=ex, edit_errors=e_))
    if k % 10 < NS: print(k, flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False)
pd.DataFrame(rows).to_csv(OUTF, index=False)
