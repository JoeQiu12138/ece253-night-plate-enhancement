"""Low-light figures on our own dark shots (team =love): processed plate crops for every method + full-frame examples."""
from fcommon import *
d = pd.read_csv(f"{OWN}/own_lowlight_improved.csv"); dk = d[d.condition == "dark"]
M = [("identity", "Input", lambda x: x), ("gamma", "Gamma 0.6", lambda x: enhance_lowlight(x, "gamma")),
     ("clahe", "CLAHE", lambda x: enhance_lowlight(x, "clahe")), ("zero_dce", "Zero-DCE", zdce),
     ("adaptive_gamma", "Adaptive γ", adaptive_gamma), ("adaptive_gamma->nlm", "Adaptive γ → NLM\n(ours)", lambda x: nlm(adaptive_gamma(x)))]
w = dk.pivot_table(index="original", columns="method", values="exact")
lum = dk.drop_duplicates("original").set_index("original").mean_luma
vis = [o for o in w.index if info.loc[o, "box_quality"] != "estimated"]
win = sorted([o for o in vis if w.loc[o, "adaptive_gamma->nlm"] == 1], key=lambda o: lum[o])
lose = [o for o in vis if w.loc[o, "adaptive_gamma->nlm"] == 0]
inv = [o for o in w.index if info.loc[o, "box_quality"] == "estimated"]
def rows_for(sel):
    rows, reads, gts, labs, agree = [], [], [], [], 0
    for o in sel:
        reg, (x0, y0, x1, y1) = region(o); crop = reg[y0:y1, x0:x1]; r, p = [], []
        for key, _, f in M:
            out = f(crop); r.append(tile(out, (0, 0, out.shape[1], out.shape[0]), pad=0)); p.append(ocr_read(out)[0])
            agree += p[-1] == dk[(dk.original == o) & (dk.method == key)].prediction.fillna("").iloc[0]
        rows.append(r); reads.append(p); gts.append(norm(info.loc[o, "plate"])); labs.append(f"{info.loc[o, 'car']}\nluma {lum[o]:.1f}")
    return rows, reads, gts, labs, agree
cols = [m[1] for m in M]
sel_main = win[::max(1, len(win) // 6)][:6] + lose[:2]
rows, reads, gts, labs, ag = rows_for(sel_main)
grid(rows, cols, "A1_own_lowlight_grid", "Low light, our dark shots: every method on the same plate crop", labs, reads, gts,
     "✓/✗ = RapidOCR exact read. 'luma' = mean image brightness (0–255). Middle characters masked for privacy.")
print("main rows agree with the experiment CSV:", ag, "/", len(sel_main) * len(M))
rows, reads, gts, labs, ag = rows_for(win[len(win) // 2:][:8] if len(win) > 8 else win)
grid(rows, cols, "A1b_own_lowlight_more", "Low light, our dark shots (more examples)", labs, reads, gts, "Middle characters masked for privacy.")
rows, reads, gts, labs, ag = rows_for(inv[:3])
grid(rows, cols, "A1c_own_lowlight_limits", "Limit: when the plate is not recorded at all (pixel values 0–2), no method recovers it", labs, reads, gts,
     "Box location estimated from neighbouring frames. Middle characters masked for privacy.")
# ---------- full-frame before / after (two dark scenes) ----------
for k, o in enumerate([win[len(win) // 2], win[-1]]):
    f = frame(o); s = f.shape[1] / info.loc[o, "W"]
    bx = tuple(int(v * s) for v in (info.loc[o, "X0"] + info.loc[o, "bx0"], info.loc[o, "Y0"] + info.loc[o, "by0"], info.loc[o, "X0"] + info.loc[o, "bx1"], info.loc[o, "Y0"] + info.loc[o, "by1"]))
    outs = [("Input (as captured)", f), ("Gamma 0.6", enhance_lowlight(f, "gamma")), ("Zero-DCE", zdce(f)), ("Adaptive γ → NLM (ours)", nlm(adaptive_gamma(f)))]
    for kind, out in OUTS.items():
        fig, axs = plt.subplots(1, 4, figsize=(11, 3.9), dpi=200)
        for ax, (t, im) in zip(axs, outs):
            show = mask_box(im, bx) if kind == "slides" else im
            ax.imshow(cv2.cvtColor(show, cv2.COLOR_BGR2RGB)); ax.set_title(t, fontsize=11, color=INK); ax.axis("off")
            ax.add_patch(plt.Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec="#f2a600", lw=1.2))
        fig.tight_layout(); fig.savefig(f"{out}/A2_own_lowlight_fullframe_{k + 1}.png", bbox_inches="tight", pad_inches=0.08); plt.close(fig)
print("done")
