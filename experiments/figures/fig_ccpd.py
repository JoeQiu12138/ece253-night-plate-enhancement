"""CCPD example figures for blur (CCPD-Blur test) and combined (CCPD-Challenge test) (team =love).
Same geometry as ccpd_blur.py / ccpd_combined.py (60% margin crop, plate resized to 188 px wide), PSFs from the result CSVs,
LPRNet read on the cut plate. CCPD is a public dataset, so plates are not masked."""
import torch
from fcommon import *
sys.path.insert(0, ROOT + "/third_party/lprnet"); from model.LPRNet import build_lprnet
CH = ['京','沪','津','渝','冀','晋','蒙','辽','吉','黑','苏','浙','皖','闽','赣','鲁','豫','鄂','湘','粤','桂','琼','川','贵','云','藏','陕','甘','青','宁','新',
      '0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z','I','O','-']
lpr = build_lprnet(lpr_max_len=8, phase=False, class_num=len(CH), dropout_rate=0)
lpr.load_state_dict(torch.load(ROOT + "/third_party/lprnet/weights/Final_LPRNet_model.pth", map_location="cpu", weights_only=True)); lpr.eval()
@torch.inference_mode()
def read(img):
    x = (cv2.resize(img, (94, 24)).astype(np.float32) - 127.5) * 0.0078125
    idx = lpr(torch.from_numpy(np.transpose(x, (2, 0, 1)).copy())[None])[0].argmax(0).tolist(); s, prev = [], None
    for i in idx:
        if i != len(CH) - 1 and i != prev: s.append(CH[i])
        prev = i
    p = "".join(s); return p[1:] if len(p) == 7 else p[1:] + "?" if p else ""
ix = pd.read_csv(f"{PACK}/ccpd/index.csv")
def load(sub, name):
    r = ix[(ix.subset == sub) & (ix.name == name)].iloc[0]; img = cv2.imread(f"{PACK}/ccpd/{sub}__{name[:-4]}.png")
    img = cv2.imdecode(cv2.imencode(".jpg", img)[1], 1)  # the experiments stored margin crops as JPEG (cv2 default quality)
    s = 188 / (r.bx1 - r.bx0)
    reg = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    b = [int(v * s) for v in (r.bx0, r.by0, r.bx1, r.by1)]; return reg, (lambda z: z[b[1]:b[3], b[0]:b[2]])
def render(rows_imgs, reads, gts, cols, name, title, note, labs):
    rows = [[tile(x, (0, 0, x.shape[1], x.shape[0]), pad=0, H=70) for x in r] for r in rows_imgs]
    R, C = len(rows), len(cols)
    fig, axs = plt.subplots(R, C, figsize=(C * 1.75 + 0.8, R * 0.95 + 0.6), dpi=200, squeeze=False)
    for i in range(R):
        for j in range(C):
            ax = axs[i, j]; ax.imshow(cv2.cvtColor(rows[i][j][0], cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
            ok = reads[i][j] == gts[i]; ax.set_xlabel(("✓ " if ok else "✗ ") + (reads[i][j] or "(none)"), fontsize=7, color=OK if ok else BAD, labelpad=1)
            if i == 0: ax.set_title(cols[j], fontsize=8, color=INK)
        axs[i, 0].set_ylabel(labs[i], fontsize=6.5, rotation=0, ha="right", va="center", color="#555555")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK); fig.text(0.01, 0.003, note, fontsize=6.5, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    for out in OUTS.values(): fig.savefig(f"{out}/{name}.png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
# ---------- CCPD-Blur ----------
b = pd.read_csv(f"{CCPD}/ccpd_blur_ccpd_blur_test.csv")
names = list(dict.fromkeys(ix[ix.subset == "blur"].name))
MB = [("identity", "Input"), ("wiener_nr", "Wiener (blind PSF)"), ("deblurgan", "DeblurGAN-v2"), ("wiener_conf", "Wiener (LPRNet-conf. PSF)"), ("wiener_conf+gan", "conf. Wiener + GAN")]
R, P, Gt, L, ag = [], [], [], [], 0
for n in names[:10]:
    reg, cut = load("blur", n); rr = b[b.name == n].set_index("method"); out = {"identity": cut(reg), "deblurgan": cut(gan(reg))}
    Ln, tn = map(int, rr.loc["wiener_nr", "psf"].split(",")); out["wiener_nr"] = cut(wiener_deblur(reg, motion_psf(Ln, tn), K=0.01))
    Lc, tc = map(int, rr.loc["wiener_conf", "psf"].split(",")); wc = reg if Lc == 0 else wiener_deblur(reg, motion_psf(Lc, tc), K=0.01)
    out["wiener_conf"] = cut(wc); out["wiener_conf+gan"] = cut(gan(wc))
    R.append([out[m] for m, _ in MB]); P.append([read(out[m]) for m, _ in MB]); Gt.append(rr.plate_6.iloc[0])
    ag += sum(P[-1][k].rstrip("?") == str(rr.loc[m, "prediction"])[1:] for k, (m, _) in enumerate(MB)); L.append(f"blur score {rr.blurriness.iloc[0]}")
print("CCPD blur agree", ag, "/", len(R) * len(MB))
render(R, P, Gt, [c for _, c in MB], "B3_ccpd_blur_examples", "CCPD-Blur: deconvolution vs. learned deblurring", "LPRNet read of the last 6 characters (province ignored); ? = wrong length. Lower blur score = more blurred.", L)
# ---------- CCPD-Challenge combined ----------
c = pd.read_csv(f"{CCPD}/ccpd_combined_challenge.csv")
AG = lambda x: nlm(adaptive_gamma(x)); GM = lambda x: enhance_lowlight(x, "gamma")
MC = [("identity", "Input"), ("E(gamma)", "Gamma"), ("E(agnlm)", "Adapt. γ → NLM"), ("gan", "DeblurGAN-v2"), ("gan->E(agnlm)", "GAN → adapt. γ/NLM"), ("E(agnlm)->gan", "adapt. γ/NLM → GAN")]
R, P, Gt, L = [], [], [], []
for n in list(dict.fromkeys(ix[ix.subset == "challenge"].name))[:8]:
    reg, cut = load("challenge", n); g = gan(reg); e = AG(reg)
    out = {"identity": cut(reg), "E(gamma)": cut(GM(reg)), "E(agnlm)": cut(e), "gan": cut(g), "gan->E(agnlm)": cut(AG(g)), "E(agnlm)->gan": cut(gan(e))}
    rr = c[c.name == n].iloc[0]
    R.append([out[m] for m, _ in MC]); P.append([read(out[m]) for m, _ in MC]); Gt.append(rr.plate_6); L.append(f"brightness {rr.brightness}\nblur {rr.blurriness}")
render(R, P, Gt, [c_ for _, c_ in MC], "C2_ccpd_challenge_examples", "CCPD-Challenge (mixed dark / blur / weather): pipelines on the same plate",
       "LPRNet read of the last 6 characters; ? = wrong length. CCPD brightness/blur fields from the file name.", L)
print("done")
