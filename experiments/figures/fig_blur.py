"""Motion-blur figures on our own blur shots (team =love). Same geometry as blur_eval.py: plate region with margin, resized
so the plate is 320 px wide; each method runs on the region; the plate box is cut out and read by RapidOCR.
PSFs are taken from the experiment CSV (no re-search)."""
from fcommon import *
d = pd.read_csv(f"{OWN}/own_blur_methods.csv")
M = [("identity", "Input"), ("wiener_nr", "Wiener\n(classical blind PSF)"), ("rl_nr", "Richardson–Lucy\n(same PSF)"),
     ("deblurgan", "DeblurGAN-v2"), ("wiener_rec", "Wiener, PSF chosen by\nOCR confidence (ours)"), ("wiener_rec_gan", "Ours + DeblurGAN-v2")]
def psf_of(o, m):
    s = d[(d.original == o) & (d.method == m)].psf.iloc[0]; L, th = (int(v.split("=")[1]) for v in s.split(",")); return L, th
def run(o):
    reg, (x0, y0, x1, y1) = region(o); bw = x1 - x0; s = 320 / bw
    reg = cv2.resize(reg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = (int(x0 * s), int(y0 * s), int(x0 * s) + int(bw * s), int(y0 * s) + int((y1 - y0) * s)); cut = lambda z: z[b[1]:b[3], b[0]:b[2]]
    Ln, tn = psf_of(o, "wiener_nr"); Lr, tr = psf_of(o, "wiener_rec")
    wr = reg if Lr == 0 else wiener_deblur(reg, motion_psf(Lr, tr), K=0.01)
    return {"identity": cut(reg), "wiener_nr": cut(wiener_deblur(reg, motion_psf(Ln, tn), K=0.01)),
            "rl_nr": cut(rl_deblur(reg, motion_psf(Ln, tn), iterations=15)), "deblurgan": cut(gan(reg)),
            "wiener_rec": cut(wr), "wiener_rec_gan": cut(gan(wr))}, (Lr, tr)
w = d.pivot_table(index="original", columns="method", values="exact"); lev = d.drop_duplicates("original").set_index("original").level
good = [o for o in w.index if lev[o] == "mild" and w.loc[o, ["deblurgan", "wiener_rec", "wiener_rec_gan"]].max() == 1 and w.loc[o, "identity"] == 0]
kept = [o for o in w.index if lev[o] == "mild" and w.loc[o, "identity"] == 1]
mild_fail = [o for o in w.index if lev[o] == "mild" and w.loc[o].max() == 0]
heavy = [o for o in w.index if lev[o] == "heavy"]
def build(sel):
    rows, reads, gts, labs, agree = [], [], [], [], 0
    for o in sel:
        outs, (Lr, tr) = run(o); r, p = [], []
        for m, _ in M:
            x = outs[m]; r.append(tile(x, (0, 0, x.shape[1], x.shape[0]), pad=0)); p.append(ocr_read(x)[0])
            agree += p[-1] == str(d[(d.original == o) & (d.method == m)].prediction.fillna("").iloc[0])
        rows.append(r); reads.append(p); gts.append(norm(info.loc[o, "plate"]))
        labs.append(f"{info.loc[o, 'car']}\n{lev[o]} blur\nours: " + ("kept input" if Lr == 0 else f"L={Lr}px"))
    return rows, reads, gts, labs, agree
cols = [m[1] for m in M]
sel = good[:4] + kept[:2] + mild_fail[:1] + heavy[:2]
rows, reads, gts, labs, ag = build(sel)
print("agree with experiment CSV:", ag, "/", len(sel) * len(M), "| good", len(good), "kept", len(kept), "heavy", len(heavy))
grid(rows, cols, "B1_own_blur_grid", "Motion blur, our shots: every method on the same plate", labs, reads, gts,
     "✓/✗ = RapidOCR exact read. Blind Wiener/RL use the PSF that minimises the gradient L1/L2 ratio; ours keeps the input when no PSF raises OCR confidence. Middle characters masked.")
rows, reads, gts, labs, ag = build(good[4:8] + kept[2:5] + heavy[2:4])
grid(rows, cols, "B1b_own_blur_more", "Motion blur, our shots (more examples)", labs, reads, gts, "Middle characters masked for privacy.")
# ---------- one blur scene, full frame + zoom ----------
o = (good or kept)[0]; f = frame(o); s = f.shape[1] / info.loc[o, "W"]
bx = tuple(int(v * s) for v in (info.loc[o, "X0"] + info.loc[o, "bx0"], info.loc[o, "Y0"] + info.loc[o, "by0"], info.loc[o, "X0"] + info.loc[o, "bx1"], info.loc[o, "Y0"] + info.loc[o, "by1"]))
outs, _ = run(o)
for kind, out in OUTS.items():
    fig = plt.figure(figsize=(9.5, 3.6), dpi=200); g = fig.add_gridspec(2, 3, width_ratios=[0.75, 1, 1], wspace=0.05)
    ax = fig.add_subplot(g[:, 0]); ax.imshow(cv2.cvtColor(mask_box(f, bx) if kind == "slides" else f, cv2.COLOR_BGR2RGB)); ax.axis("off")
    ax.add_patch(plt.Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec="#f2a600", lw=1.2)); ax.set_title("Captured while moving the phone", fontsize=10)
    for k, (m, t) in enumerate([("identity", "Input"), ("wiener_nr", "Blind Wiener"), ("deblurgan", "DeblurGAN-v2"), ("wiener_rec_gan", "Ours + DeblurGAN-v2")]):
        a = fig.add_subplot(g[k // 2, 1 + k % 2]); x = outs[m]; bb = (0, 0, x.shape[1], x.shape[0])
        a.imshow(cv2.cvtColor(mask_box(x, bb) if kind == "slides" else x, cv2.COLOR_BGR2RGB)); a.axis("off"); a.set_title(t, fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/B2_own_blur_scene.png", bbox_inches="tight", pad_inches=0.08); plt.close(fig)
print("done")
