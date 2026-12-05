"""Result charts for the final presentation (team =love): one figure per artifact, two panels (our data | CCPD), same method
order in both, identity as the dashed reference. All numbers read from the experiment CSVs."""
from fcommon import *
from scipy.stats import binomtest
GRAY, LIGHT, BLUE = "#a3a3a3", "#c4d7ee", "#257de0"
def acc(df, key, col, m): return 100 * df[df[key] == m][col].mean()
def panel(ax, items, title, n):
    labels = [i[0] for i in items]; vals = [i[1] for i in items]; kinds = [i[2] for i in items]
    y = np.arange(len(items))[::-1]; colors = [{"ref": GRAY, "base": LIGHT, "ours": BLUE}[k] for k in kinds]
    ax.barh(y, vals, color=colors, height=0.62, zorder=3)
    ref = [v for v, k in zip(vals, kinds) if k == "ref"][0]; ax.axvline(ref, color="#555555", ls=(0, (3, 3)), lw=0.9, zorder=4)
    for yy, v, k in zip(y, vals, kinds): ax.text(max(v, ref) + max(vals) * 0.015, yy, f"{v:.1f}%", va="center", fontsize=8, color=INK, fontweight="bold" if k == "ours" else "normal")
    ax.set_yticks(y, labels, fontsize=8.5); ax.set_xlim(0, max(vals) * 1.22); ax.set_title(f"{title}  (n = {n})", fontsize=10, loc="left", color=INK)
    ax.grid(axis="x", color="#eeeeee", zorder=0); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]; ax.tick_params(length=0, labelsize=8)
    ax.set_xlabel("Exact plate accuracy", fontsize=8, color="#555555")
def save(fig, name, note):
    fig.text(0.01, 0.005, note, fontsize=7, color="#666666"); fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    for out in OUTS.values(): fig.savefig(f"{out}/{name}.png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
# ---------- A: low light ----------
o = pd.read_csv(f"{OWN}/own_lowlight_improved.csv"); o = o[o.condition == "dark"]
c = pd.read_csv(f"{CCPD}/ccpd_lowlight_candidates.csv"); c = c[c.split == "test"]
t = pd.read_csv("/mnt/user-data/outputs/ccpd_final/tdce/tdce_eval_final.csv"); t = t[t.split == "test"]
lu = pd.read_csv(f"{CCPD}/ccpd_crop_luma.csv"); tt = t.pivot_table(index=["subset", "name"], columns="method", values="exact").reset_index().merge(lu[lu.split == "test"], on=["subset", "name"])
gate = 100 * np.where(tt.crop_luma < 60, tt.tdce, tt.identity).mean()
ot = pd.read_csv("/mnt/user-data/outputs/ccpd_final/tdce/own_tdce.csv"); ot = ot[ot.condition == "dark"]
ow = ot.pivot_table(index="original", columns="method", values="exact"); ol = ot.drop_duplicates("original").set_index("original").crop_luma.loc[ow.index]
own_router = 100 * np.where(ol < 5, ow["adaptive_gamma->nlm"], np.where(ol < 60, ow["tdce"], ow["identity"])).mean()
A_own = [("Input (no processing)", acc(o, "method", "exact", "identity"), "ref"), ("Gamma 0.6", acc(o, "method", "exact", "gamma"), "base"),
         ("CLAHE", acc(o, "method", "exact", "clahe"), "base"), ("CLAHE + gamma", acc(o, "method", "exact", "clahe_gamma"), "base"),
         ("Zero-DCE", acc(o, "method", "exact", "zero_dce"), "base"), ("Adaptive γ (ours)", acc(o, "method", "exact", "adaptive_gamma"), "ours"),
         ("Adaptive γ → NLM (ours)", acc(o, "method", "exact", "adaptive_gamma->nlm"), "ours"), ("Luminance router (final)", own_router, "ours")]
A_cc = [("Input (no processing)", acc(c, "method", "exact", "identity"), "ref"), ("Gamma 0.6", acc(c, "method", "exact", "gamma"), "base"),
        ("CLAHE", acc(c, "method", "exact", "clahe"), "base"), ("CLAHE + gamma", acc(c, "method", "exact", "clahe_gamma"), "base"),
        ("Zero-DCE", acc(c, "method", "exact", "zero_dce"), "base"), ("Adaptive γ → NLM (ours)", acc(c, "method", "exact", "adaptive_gamma->nlm"), "ours"),
        ("TD-CE, always on (ours)", acc(t, "method", "exact", "tdce"), "ours"), ("Luminance router (final)", gate, "ours")]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), dpi=200)
panel(axs[0], A_own, "Our dark shots · RapidOCR", 36); panel(axs[1], A_cc, "CCPD test · LPRNet", 1693)
fig.suptitle("Low light: effect on the whole system (plate read exactly right)", x=0.01, ha="left", fontsize=11.5)
save(fig, "A3_results_lowlight", "Router: crop luma < 5 → adaptive γ → NLM; 5–60 → TD-CE; else no processing (thresholds from CCPD validation). Dashed line = no processing.")
print("A", [round(v, 1) for _, v, _ in A_own], [round(v, 2) for _, v, _ in A_cc])
# ---------- B: blur ----------
ob = pd.read_csv(f"{OWN}/own_blur_methods.csv"); cb = pd.read_csv(f"{CCPD}/ccpd_blur_ccpd_blur_test.csv")
gr = pd.read_csv(f"{CCPD}/ccpd_blur_gate_results.csv"); g_sel = gr[gr.method.str.contains("select")].test_exact.iloc[0]
names = [("identity", "Input (no processing)", "ref"), ("wiener_nr", "Wiener, blind PSF", "base"), ("rl_nr", "Richardson–Lucy, blind PSF", "base"),
         ("deblurgan", "DeblurGAN-v2", "base")]
B_own = [(l, acc(ob, "method", "exact", m), k) for m, l, k in names] + [("Wiener, OCR-confidence PSF (ours)", acc(ob, "method", "exact", "wiener_rec"), "ours"),
                                                                         ("Ours + DeblurGAN-v2", acc(ob, "method", "exact", "wiener_rec_gan"), "ours")]
B_cc = [(l, acc(cb, "method", "exact", m), k) for m, l, k in names] + [("Wiener, LPRNet-confidence PSF (ours)", acc(cb, "method", "exact", "wiener_conf"), "ours"),
                                                                        ("Ours + DeblurGAN-v2", acc(cb, "method", "exact", "wiener_conf+gan"), "ours"),
                                                                        ("Confidence-margin gate (final)", g_sel, "ours")]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.7), dpi=200)
panel(axs[0], B_own, "Our blur shots · RapidOCR", 56); panel(axs[1], B_cc, "CCPD-Blur test · LPRNet", 500)
fig.suptitle("Motion blur: effect on the whole system", x=0.01, ha="left", fontsize=11.5)
save(fig, "B4_results_blur", "Gate: deblur only if recognizer confidence rises by > δ (δ tuned on CCPD validation → never fires). Dashed line = no processing.")
print("B", [round(v, 1) for _, v, _ in B_own], [round(v, 2) for _, v, _ in B_cc])
# ---------- C: combined ----------
oc = pd.read_csv(f"{OWN}/own_combined.csv"); cc = pd.read_csv(f"{CCPD}/ccpd_combined_challenge.csv")
C_own = [(l, acc(oc, "pipeline", "exact", m), k) for m, l, k in [("identity", "Input (no processing)", "ref"), ("gan only", "Deblur only (GAN)", "base"),
         ("wiener only", "Deblur only (Wiener)", "base"), ("E(gamma)", "Enhance only (gamma)", "base"), ("E(zdce)", "Enhance only (Zero-DCE)", "base"),
         ("E(gamma)->wiener", "Gamma → Wiener", "base"), ("wiener->E(gamma)", "Wiener → Gamma", "base"), ("E(gamma)->gan", "Gamma → GAN", "base"),
         ("gan->E(gamma)", "GAN → Gamma", "base"), ("gan->E(zdce)", "GAN → Zero-DCE", "base")]]
C_cc = [(l, acc(cc, "pipeline", "exact", m), k) for m, l, k in [("identity", "Input (no processing)", "ref"), ("gan", "Deblur only (GAN)", "base"),
        ("wiener", "Deblur only (Wiener)", "base"), ("E(gamma)", "Enhance only (gamma)", "base"), ("E(agnlm)", "Enhance only (adapt. γ → NLM)", "base"),
        ("E(gamma)->wiener", "Gamma → Wiener", "base"), ("wiener->E(gamma)", "Wiener → Gamma", "base"), ("E(gamma)->gan", "Gamma → GAN", "base"),
        ("gan->E(gamma)", "GAN → Gamma", "base"), ("gan->E(agnlm)", "GAN → adapt. γ/NLM", "base"), ("select(conf)", "Pick by recognizer confidence", "base")]]
best_own = max(C_own[1:], key=lambda r: r[1]); best_cc = max(C_cc[1:], key=lambda r: r[1])
C_own = [(l, v, "ours" if (k != "ref" and v == best_own[1]) else k) for l, v, k in C_own]; C_cc = [(l, v, "ours" if (k != "ref" and v == best_cc[1]) else k) for l, v, k in C_cc]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)
panel(axs[0], C_own, "Our dark + blur shots · RapidOCR", 22); panel(axs[1], C_cc, "CCPD-Challenge test · LPRNet", 300)
fig.suptitle("Combined artifacts: which pipeline is best when both are present?", x=0.01, ha="left", fontsize=11.5)
save(fig, "C3_results_combined", "Blue = best pipeline(s) in each panel. Our dark+blur set: only 5 of 22 shots have a visible plate. Dashed line = no processing.")
print("C", [(l, round(v, 1)) for l, v, _ in C_own], [(l, round(v, 2)) for l, v, _ in C_cc])
