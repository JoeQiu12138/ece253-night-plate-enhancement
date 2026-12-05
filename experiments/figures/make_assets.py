"""Tables (LaTeX) and figures for the final report, computed straight from the experiment CSVs (team =love)."""
import os, json, shutil, numpy as np, pandas as pd
from scipy.stats import binomtest
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.path.dirname(os.path.abspath(__file__)) + "/tex"; os.makedirs(OUT + "/figs", exist_ok=True)
OWN = "/mnt/user-data/outputs/own_data_v2"; CC = "/mnt/user-data/outputs/ccpd_final/results"; TD = "/mnt/user-data/outputs/ccpd_final/tdce"
TILES = "/tmp/claude-0/-home-claude/1a163634-874b-5294-ace0-ea0de8c3cc31/scratchpad/final/deck/tiles"

def fb(ref, x):
    f = int(((ref == 0) & (x == 1)).sum()); b = int(((ref == 1) & (x == 0)).sum())
    return f, b, (binomtest(f, f + b).pvalue if f + b else 1.0)
def pv(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
def pct(x): return f"{100 * x:.1f}"
def write(name, s): open(f"{OUT}/{name}.tex", "w").write(s)

# ----------------------------------------------------------------- own low light
d = pd.read_csv(f"{OWN}/own_lowlight_improved.csv")
def own_ll(cond, mask=None):
    x = d[d.condition == cond]; w = x.pivot_table(index="original", columns="method", values="exact")
    e = x.pivot_table(index="original", columns="method", values="edit_errors"); g = x.pivot_table(index="original", columns="method", values="gt_len")
    q = x.drop_duplicates("original").set_index("original").box_quality.loc[w.index]
    if mask == "vis": w, e, g = w[q != "estimated"], e[q != "estimated"], g[q != "estimated"]
    return w, e, g
rows = [("identity", "No processing"), ("gamma", "Gamma ($\\gamma=0.6$)"), ("clahe", "CLAHE"), ("clahe_gamma", "CLAHE + gamma"), ("zero_dce", "Zero-DCE~\\cite{guo2020zerodce}"),
        ("adaptive_gamma", "Adaptive $\\gamma$ (ours)"), ("nlm->adaptive_gamma", "NLM $\\rightarrow$ adaptive $\\gamma$"), ("adaptive_gamma->nlm", "Adaptive $\\gamma \\rightarrow$ NLM (ours)")]
wa, ea, ga = own_ll("dark"); wv, _, _ = own_ll("dark", "vis"); wd, _, _ = own_ll("darkblur")
s = ["\\begin{tabular}{lrrrrc}\\toprule", "Method & All & Visible & CER & D+B & Fix/Brk \\\\", " & (36) & (22) & (36) & (22) & vs.\\ none\\\\\\midrule"]
for m, lab in rows:
    f, b, p = fb(wa["identity"], wa[m]); cer = ea[m].sum() / ga[m].sum()
    bold = m == "adaptive_gamma->nlm"
    cell = lambda v: f"\\textbf{{{v}}}" if bold else v
    s.append(f"{lab} & {cell(pct(wa[m].mean()))} & {cell(pct(wv[m].mean()))} & {cer:.2f} & {pct(wd[m].mean())} & " + ("--" if m == "identity" else f"{f}/{b}") + " \\\\")
s += ["\\bottomrule\\end{tabular}"]; write("tab_ll_own", "\n".join(s))
NUM = {"ll_own_vs_gamma": fb(wa["gamma"], wa["adaptive_gamma->nlm"])}

# ----------------------------------------------------------------- CCPD low light (+ TD-CE)
c = pd.read_csv(f"{CC}/ccpd_lowlight_candidates.csv"); c = c[c.split == "test"]
t = pd.read_csv(f"{TD}/tdce_eval_final.csv"); t = t[t.split == "test"]
lu = pd.read_csv(f"{CC}/ccpd_crop_luma.csv")
k = ["subset", "name"]
allm = pd.concat([c[k + ["method", "exact", "edit_errors"]], t[t.method == "tdce"][k + ["method", "exact", "edit_errors"]]])
W = allm.pivot_table(index=k, columns="method", values="exact").reset_index().merge(lu[lu.split == "test"][k + ["crop_luma"]], on=k)
E = allm.pivot_table(index=k, columns="method", values="edit_errors").reset_index()
W["router"] = np.where(W.crop_luma < 5, W["adaptive_gamma->nlm"], np.where(W.crop_luma < 60, W.tdce, W.identity))
E["router"] = np.where(W.crop_luma < 5, E["adaptive_gamma->nlm"], np.where(W.crop_luma < 60, E.tdce, E.identity))
crow = [("identity", "No processing"), ("gamma", "Gamma"), ("clahe", "CLAHE"), ("clahe_gamma", "CLAHE + gamma"), ("zero_dce", "Zero-DCE"),
        ("adaptive_gamma", "Adaptive $\\gamma$"), ("adaptive_gamma->nlm", "Adapt.\\ $\\gamma \\rightarrow$ NLM"), ("tdce", "TD-CE (ours)"), ("router", "Router (final, ours)")]
s = ["\\begin{tabular}{lrrrrrrl}\\toprule", "Method & All & Base & DB & Blur & Chal. & CER & Fix/Brk ($p$) \\\\\\midrule"]
for m, lab in crow:
    f, b, p = fb(W.identity, W[m]); by = W.groupby("subset")[m].mean()
    bold = m in ("tdce", "router"); cell = (lambda v: f"\\textbf{{{v}}}") if bold else (lambda v: v)
    s.append(f"{lab} & {cell(pct(W[m].mean()))} & {pct(by['ccpd_base'])} & {pct(by['ccpd_db'])} & {pct(by['ccpd_blur'])} & {pct(by['ccpd_challenge'])} & {E[m].mean() / 6:.3f} & "
             + ("--" if m == "identity" else f"{f}/{b} ({pv(p)})") + " \\\\")
s += ["\\bottomrule\\end{tabular}"]; write("tab_ll_ccpd", "\n".join(s))
NUM["ccpd_n"] = len(W); NUM["ccpd_sub_n"] = W.groupby("subset").size().to_dict()
bins = pd.cut(W.crop_luma, [0, 40, 60, 90, 256]); NUM["bins"] = {k2: {str(a): v for a, v in d2.items()} for k2, d2 in W.groupby(bins, observed=True)[["identity", "zero_dce", "tdce"]].mean().round(3).to_dict().items()}
NUM["bins_n"] = W.groupby(bins, observed=True).size().astype(int).tolist()
NUM["router_fire"] = {"lt5": int((W.crop_luma < 5).sum()), "5to60": int(((W.crop_luma >= 5) & (W.crop_luma < 60)).sum())}

# ----------------------------------------------------------------- own blur
ob = pd.read_csv(f"{OWN}/own_blur_methods.csv"); wb = ob.pivot_table(index="original", columns="method", values="exact")
eb = ob.pivot_table(index="original", columns="method", values="edit_errors"); gb = ob.pivot_table(index="original", columns="method", values="gt_len")
lev = ob.drop_duplicates("original").set_index("original").level.loc[wb.index]
brow = [("identity", "No processing"), ("wiener_nr", "Wiener, blind PSF"), ("rl_nr", "Richardson--Lucy, blind PSF"), ("deblurgan", "DeblurGAN-v2~\\cite{kupyn2019deblurganv2}"),
        ("wiener_rec", "Wiener, OCR-conf.\\ PSF (ours)"), ("wiener_rec_gan", "Ours + DeblurGAN-v2")]
s = ["\\begin{tabular}{lrrrrc}\\toprule", "Method & All & Mild & Heavy & CER & Fix/Brk \\\\", " & (56) & (26) & (30) & & \\\\\\midrule"]
for m, lab in brow:
    f, b, p = fb(wb.identity, wb[m]); bold = m == "wiener_rec_gan"; cell = (lambda v: f"\\textbf{{{v}}}") if bold else (lambda v: v)
    s.append(f"{lab} & {cell(pct(wb[m].mean()))} & {pct(wb[m][lev == 'mild'].mean())} & {pct(wb[m][lev == 'heavy'].mean())} & {eb[m].sum() / gb[m].sum():.2f} & "
             + ("--" if m == "identity" else f"{f}/{b}") + " \\\\")
s += ["\\bottomrule\\end{tabular}"]; write("tab_bl_own", "\n".join(s))
NUM["bl_keep"] = int((ob[ob.method == "wiener_rec"].psf.str.startswith("L=0")).sum())

# ----------------------------------------------------------------- CCPD blur
cb = pd.read_csv(f"{CC}/ccpd_blur_ccpd_blur_test.csv"); WB = cb.pivot_table(index="name", columns="method", values="exact"); EB = cb.pivot_table(index="name", columns="method", values="edit_errors")
meta = cb.drop_duplicates("name").set_index("name"); q1, q2 = meta.blurriness.quantile([1 / 3, 2 / 3]).values
ter = [meta.index[meta.blurriness <= q1], meta.index[(meta.blurriness > q1) & (meta.blurriness <= q2)], meta.index[meta.blurriness > q2]]
gate = pd.read_csv(f"{CC}/ccpd_blur_gate_results.csv")
cbrow = [("identity", "No processing"), ("wiener_nr", "Wiener, blind PSF"), ("rl_nr", "Richardson--Lucy, blind PSF"), ("deblurgan", "DeblurGAN-v2"),
         ("wiener_conf", "Wiener, LPRNet-conf.\\ PSF"), ("wiener_conf+gan", "LPRNet-conf.\\ Wiener + GAN")]
s = ["\\begin{tabular}{lrrrrrl}\\toprule", "Method & All & T1 & T2 & T3 & CER & Fix/Brk ($p$) \\\\\\midrule"]
for m, lab in cbrow:
    f, b, p = fb(WB.identity, WB[m])
    s.append(f"{lab} & {pct(WB[m].mean())} & " + " & ".join(pct(WB.loc[ix, m].mean()) for ix in ter) + f" & {EB[m].mean() / 6:.3f} & " + ("--" if m == "identity" else f"{f}/{b} ({pv(p)})") + " \\\\")
g = gate[gate.method.str.contains("select")].iloc[0]
s.append(f"\\textbf{{Confidence-margin gate (final)}} & \\textbf{{{g.test_exact:.1f}}} & " + " & ".join(pct(WB.loc[ix, 'identity'].mean()) for ix in ter) + f" & {EB['identity'].mean() / 6:.3f} & 0/0 \\\\")
s += ["\\bottomrule\\end{tabular}"]; write("tab_bl_ccpd", "\n".join(s))
NUM["ter_n"] = [len(x) for x in ter]; NUM["ter_q"] = [float(q1), float(q2)]
NUM["conf_keep"] = int((cb[cb.method == "wiener_conf"].psf.astype(str).str.startswith("0,")).sum())

# ----------------------------------------------------------------- combined
oc = pd.read_csv(f"{OWN}/own_combined.csv"); WO = oc.pivot_table(index="original", columns="pipeline", values="exact")
vis = oc.drop_duplicates("original").set_index("original").box_quality.loc[WO.index] != "estimated"
cc = pd.read_csv(f"{CC}/ccpd_combined_challenge.csv"); WC = cc.pivot_table(index="name", columns="pipeline", values="exact")
mc = cc.drop_duplicates("name").set_index("name"); dark = mc.index[mc.brightness < 60]
rowsC = [("No processing", "identity", "identity"), ("Deblur only: DeblurGAN-v2", "gan only", "gan"), ("Deblur only: Wiener", "wiener only", "wiener"),
         ("Enhance only (E)", "E(gamma)", "E(agnlm)"), ("E $\\rightarrow$ Wiener", "E(gamma)->wiener", "E(gamma)->wiener"), ("Wiener $\\rightarrow$ E", "wiener->E(gamma)", "wiener->E(gamma)"),
         ("E $\\rightarrow$ DeblurGAN-v2", "E(gamma)->gan", "E(agnlm)->gan"), ("DeblurGAN-v2 $\\rightarrow$ E", "gan->E(gamma)", "gan->E(agnlm)"),
         ("DeblurGAN-v2 $\\rightarrow$ Zero-DCE", "gan->E(zdce)", None), ("Select by recognizer conf.", None, "select(conf)")]
s = ["\\begin{tabular}{lrrrrl}\\toprule", " & \\multicolumn{2}{c}{Own D+B} & \\multicolumn{3}{c}{CCPD-Challenge} \\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
     "Pipeline & All & Vis. & All & Dark & Fix/Brk \\\\", " & (22) & (5) & (300) & (34) & \\\\\\midrule"]
for lab, mo, mcc in rowsC:
    o1 = pct(WO[mo].mean()) if mo else "--"; o2 = pct(WO[mo][vis].mean()) if mo else "--"
    if mcc:
        f, b, p = fb(WC.identity, WC[mcc]); c1 = pct(WC[mcc].mean()); c2 = pct(WC.loc[WC.index.intersection(dark), mcc].mean()); fbs = "--" if mcc == "identity" else f"{f}/{b}"
    else: c1 = c2 = fbs = "--"
    s.append(f"{lab} & {o1} & {o2} & {c1} & {c2} & {fbs} \\\\")
s += ["\\bottomrule\\end{tabular}"]; write("tab_comb", "\n".join(s))
NUM["gan_only"] = fb(WC.identity, WC.gan)

# ----------------------------------------------------------------- crop-luminance distribution figure
ot = pd.read_csv(f"{TD}/own_tdce.csv").drop_duplicates("original")
fig, ax = plt.subplots(figsize=(3.4, 1.9), dpi=300)
bins_ = np.arange(0, 256, 8)
ax.hist(lu[(lu.split == "test") & (lu.subset == "ccpd_db")].crop_luma, bins=bins_, color="#9dc8f7", label="CCPD-DB (500)", density=True)
ax.hist(lu[(lu.split == "test") & (lu.subset == "ccpd_base")].crop_luma, bins=bins_, color="#c9d1dc", alpha=0.8, label="CCPD-Base (393)", density=True)
ax.hist(ot[ot.condition == "dark"].crop_luma, bins=bins_, color="#e76624", label="Our dark shots (36)", density=True)
ax.axvline(5, color="#333333", lw=0.8, ls="--"); ax.axvline(60, color="#333333", lw=0.8, ls=":")
ax.text(6, ax.get_ylim()[1] * 0.92, "5", fontsize=6); ax.text(61, ax.get_ylim()[1] * 0.92, "60", fontsize=6)
ax.set_xlabel("Mean luminance of the plate crop (0--255)".replace("--", "–"), fontsize=7); ax.set_ylabel("Density", fontsize=7)
ax.tick_params(labelsize=6); [ax.spines[x].set_visible(False) for x in ("top", "right")]; ax.legend(fontsize=6, frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/figs/luma_hist.pdf"); plt.close()
NUM["own_dark_luma_max"] = float(ot[ot.condition == "dark"].crop_luma.max()); NUM["db_luma_median"] = float(lu[(lu.split == "test") & (lu.subset == "ccpd_db")].crop_luma.median())

# ----------------------------------------------------------------- copy tiles / figures
for f in os.listdir(TILES):
    if f.endswith((".png", ".jpg")): shutil.copy(f"{TILES}/{f}", f"{OUT}/figs/{f}")
shutil.copy(f"{TILES}/tiles.json", f"{OUT}/figs/tiles.json")
shutil.copy(f"{TD}/tdce_by_brightness.png", f"{OUT}/figs/tdce_by_brightness.png")
json.dump(NUM, open(f"{OUT}/numbers.json", "w"), indent=1, default=str); print(json.dumps(NUM, indent=1, default=str))
