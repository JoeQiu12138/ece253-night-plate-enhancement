"""Combined dark + blur figures on our own shots (team =love). Same geometry as combined.py; Wiener PSF re-searched by
OCR confidence exactly as in the experiment (L in 9..59, horizontal)."""
from fcommon import *
d = pd.read_csv(f"{OWN}/own_combined.csv"); LS, TH, K = [9, 15, 25, 39, 59], [0], 0.01
G = lambda x: enhance_lowlight(x, "gamma")
def wsearch(reg, cut, post=lambda z: z):
    best = (ocr_read(cut(post(reg)))[1], reg)
    for L in LS:
        for th in TH:
            w = wiener_deblur(reg, motion_psf(L, th), K=K); c = ocr_read(cut(post(w)))[1]
            if c > best[0]: best = (c, w)
    return best[1]
M = [("identity", "Input"), ("E(gamma)", "Gamma only"), ("E(zdce)", "Zero-DCE only"), ("gan only", "DeblurGAN only"),
     ("E(gamma)->wiener", "Gamma → Wiener"), ("wiener->E(gamma)", "Wiener → Gamma"), ("E(gamma)->gan", "Gamma → GAN"),
     ("gan->E(gamma)", "GAN → Gamma"), ("gan->E(zdce)", "GAN → Zero-DCE")]
def run(o):
    reg, (x0, y0, x1, y1) = region(o); bw = x1 - x0; s = 320 / bw
    reg = cv2.resize(reg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = (int(x0 * s), int(y0 * s), int(x0 * s) + int(bw * s), int(y0 * s) + int((y1 - y0) * s)); cut = lambda z: z[b[1]:b[3], b[0]:b[2]]
    e = G(reg); gr = gan(reg)
    return {"identity": cut(reg), "E(gamma)": cut(e), "E(zdce)": cut(zdce(reg)), "gan only": cut(gr),
            "E(gamma)->wiener": cut(wsearch(e, cut)), "wiener->E(gamma)": cut(G(wsearch(reg, cut, post=G))),
            "E(gamma)->gan": cut(gan(e)), "gan->E(gamma)": cut(G(gr)), "gan->E(zdce)": cut(zdce(gr))}
w = d.pivot_table(index="original", columns="pipeline", values="exact")
q = d.drop_duplicates("original").set_index("original")
vis = [o for o in w.index if q.loc[o, "box_quality"] != "estimated"]; inv = [o for o in w.index if q.loc[o, "box_quality"] == "estimated"]
sel = sorted(vis, key=lambda o: -w.loc[o].sum()) + inv[:2]
rows, reads, gts, labs, agree = [], [], [], [], 0
for o in sel:
    outs = run(o); r, p = [], []
    for m, _ in M:
        x = outs[m]; r.append(tile(x, (0, 0, x.shape[1], x.shape[0]), pad=0)); p.append(ocr_read(x)[0])
        agree += p[-1] == str(d[(d.original == o) & (d.pipeline == m)].prediction.fillna("").iloc[0])
    rows.append(r); reads.append(p); gts.append(norm(info.loc[o, "plate"]))
    labs.append(f"{info.loc[o, 'car']}\n{q.loc[o, 'level']}\nluma {q.loc[o, 'mean_luma']:.1f}")
print("agree:", agree, "/", len(sel) * len(M), "visible", len(vis))
grid(rows, [m[1] for m in M], "C1_own_combined_grid", "Dark + blur together, our shots: which order works?", labs, reads, gts,
     "✓/✗ = RapidOCR exact read. Last rows: plate not recorded (box estimated). Middle characters masked for privacy.")
print("done")
