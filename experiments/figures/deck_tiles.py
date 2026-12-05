"""Example tiles for the final deck (team =love): per artifact, 2 own rows + 2 CCPD rows, 4 columns each.
Every tile is re-read by the recognizer the experiment used; tiles.json records the read and whether it is exactly right,
and whether it matches the experiment CSV. Own plates (strangers' cars) are pixelated in the middle three characters
and their reads shown as XX···XX. CCPD is public and left as is."""
import json, tarfile, torch
from fcommon import *
TD = "/mnt/user-data/outputs/ccpd_final/tdce"; OUTD = f"{HERE}/deck/tiles"; os.makedirs(OUTD, exist_ok=True)
sys.path.insert(0, ROOT + "/third_party/lprnet"); from model.LPRNet import build_lprnet
CH = ['京','沪','津','渝','冀','晋','蒙','辽','吉','黑','苏','浙','皖','闽','赣','鲁','豫','鄂','湘','粤','桂','琼','川','贵','云','藏','陕','甘','青','宁','新',
      '0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z','I','O','-']
lpr = build_lprnet(lpr_max_len=8, phase=False, class_num=len(CH), dropout_rate=0)
lpr.load_state_dict(torch.load(ROOT + "/third_party/lprnet/weights/Final_LPRNet_model.pth", map_location="cpu", weights_only=True)); lpr.eval()
def dec(logits):
    s, prev = [], None
    for i in logits.argmax(0).tolist():
        if i != len(CH) - 1 and i != prev: s.append(CH[i])
        prev = i
    return "".join(s)
@torch.inference_mode()
def lread(img): return dec(lpr(torch.from_numpy(np.transpose((cv2.resize(img, (94, 24)).astype(np.float32) - 127.5) * 0.0078125, (2, 0, 1)).copy())[None])[0])
def p6(p): return p[1:] if len(p) == 7 else (p[1:] + "?" if p else "")
_argv = sys.argv; sys.argv = ["x", ROOT, "x", "x"]; sys.path.insert(0, TD); import tdce as T; sys.argv = _argv
net = T.CurveNet(); net.load_state_dict(torch.load(f"{TD}/tdce_bc.pt", weights_only=False)["state"]); net.eval(); tl = T.lprnet().eval()
@torch.inference_mode()
def tdce_pair(img188):
    x94 = torch.from_numpy(cv2.resize(img188, (94, 24)).astype(np.float32) / 255).permute(2, 0, 1)[None]
    a = torch.nn.functional.interpolate(net.curves(x94), size=img188.shape[:2], mode="bilinear", align_corners=False)
    disp = (net.apply(torch.from_numpy(img188.astype(np.float32) / 255).permute(2, 0, 1)[None], a)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return disp, T.decode(tl(T.to_lpr(net(x94)[0])))[0]
LAB = pd.read_csv(f"{CCPD}/labels_official.csv", dtype=str); LAB["name"] = LAB.crop_path.map(os.path.basename)
P6 = {(r.subset, r.name): r.plate_6 for r in LAB.itertuples()}
meta, H = {}, 220
def save(key, img, read, gt, own):
    s = H / img.shape[0]; im = cv2.resize(img, (max(1, int(img.shape[1] * s)), H), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if own: im = mask_box(im, (0, 0, im.shape[1], im.shape[0]))
    cv2.imwrite(f"{OUTD}/{key}.png", im)
    meta[key] = dict(read=(mask_text(read) if own else read) or "(no read)", ok=bool(read == gt), w=im.shape[1], h=im.shape[0])
def pick_cars(origs, k=2):
    seen, out = set(), []
    for o in origs:
        if info.loc[o, "car"] not in seen: out.append(o); seen.add(info.loc[o, "car"])
    return out[:k]
def own_rows(prefix, sel, fns, csv_df, csv_key, csv_methods, labeler):
    agree = 0
    for r, o in enumerate(sel):
        outs = fns(o); gt = norm(info.loc[o, "plate"])
        for c, x in enumerate(outs):
            rd = ocr_read(x)[0]; save(f"{prefix}_own_{r}_{c}", x, rd, gt, own=True)
            agree += rd == str(csv_df[(csv_df.original == o) & (csv_df[csv_key] == csv_methods[c])].prediction.fillna("").iloc[0])
        meta[f"{prefix}_own_{r}"] = dict(label=labeler(o))
    print(prefix, "own agree", agree, "/", 4 * len(sel))

# ======================= LOW LIGHT =======================
d = pd.read_csv(f"{OWN}/own_lowlight_improved.csv"); dk = d[d.condition == "dark"]; w = dk.pivot_table(index="original", columns="method", values="exact")
vis = [o for o in w.index if info.loc[o, "box_quality"] != "estimated"]
c1 = [o for o in vis if w.loc[o, "adaptive_gamma->nlm"] == 1 and w.loc[o, "identity"] == 0 and w.loc[o, "zero_dce"] == 0]
c2 = [o for o in vis if w.loc[o, "adaptive_gamma->nlm"] == 1 and w.loc[o, "identity"] == 0 and o not in c1]
def ll_own(o):
    reg, (x0, y0, x1, y1) = region(o); crop = reg[y0:y1, x0:x1]
    return [crop, enhance_lowlight(crop, "gamma"), zdce(crop), nlm(adaptive_gamma(crop))]
own_rows("ll", pick_cars(c1 + c2), ll_own, dk, "method", ["identity", "gamma", "zero_dce", "adaptive_gamma->nlm"],
         lambda o: f"{info.loc[o, 'car']} · brightness {info.loc[o, 'mean_luma']:.1f} / 255")
tarfile.open("/mnt/user-data/uploads/Downloads/final_pack/ccpd_ll.tar").extractall(f"{HERE}/pack")
t = pd.read_csv(f"{TD}/tdce_eval_final.csv"); t = t[t.split == "test"]; lu = pd.read_csv(f"{CCPD}/ccpd_crop_luma.csv")
good = []
for fn in sorted(os.listdir(f"{HERE}/pack/ccpd_ll")):
    sub, rest = fn.split("__"); name = rest[:-4] + ".jpg"; gt = P6[(sub, name)]
    im = cv2.imread(f"{HERE}/pack/ccpd_ll/{fn}"); im = cv2.imdecode(cv2.imencode(".jpg", im)[1], 1); im = cv2.resize(im, (188, 48), interpolation=cv2.INTER_AREA)
    tdd, tdr = tdce_pair(im); outs = [im, enhance_lowlight(im, "gamma"), zdce(im)]; reads = [lread(x) for x in outs] + [tdr]
    rr = t[(t.subset == sub) & (t.name == name)].set_index("method")
    ok = [len(p) == 7 and p[1:] == gt for p in reads]; agree = reads[0] == rr.loc["identity", "prediction"] and reads[3] == rr.loc["tdce", "prediction"]
    if ok == [False, False, False, True] and agree: good.append((sub, name, outs + [tdd], reads, gt))
print("ccpd low-light usable rows:", len(good))
seen = set()
good.sort(key=lambda g: (g[0] != "ccpd_db", lu[(lu.subset == g[0]) & (lu.name == g[1])].crop_luma.iloc[0]))
rows = [g for g in good if not (g[4] in seen or seen.add(g[4]))][:2]
for r, (sub, name, outs, reads, gt) in enumerate(rows):
    for c, (x, p) in enumerate(zip(outs, reads)): save(f"ll_ccpd_{r}_{c}", x, p6(p), gt, own=False)
    L = lu[(lu.subset == sub) & (lu.name == name)].crop_luma.iloc[0]
    meta[f"ll_ccpd_{r}"] = dict(label=f"{sub.replace('ccpd_', 'CCPD-').replace('db', 'DB')} · brightness {L:.0f} / 255")

# ======================= BLUR =======================
ob = pd.read_csv(f"{OWN}/own_blur_methods.csv"); wb = ob.pivot_table(index="original", columns="method", values="exact")
lev = ob.drop_duplicates("original").set_index("original").level
b1 = [o for o in wb.index if wb.loc[o, "wiener_rec_gan"] == 1 and wb.loc[o, "identity"] == 0]
def psf(o, m):
    s = ob[(ob.original == o) & (ob.method == m)].psf.iloc[0]; return tuple(int(v.split("=")[1]) for v in s.split(","))
def bl_own(o):
    reg, (x0, y0, x1, y1) = region(o); bw = x1 - x0; s = 320 / bw; reg = cv2.resize(reg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = (int(x0 * s), int(y0 * s), int(x0 * s) + int(bw * s), int(y0 * s) + int((y1 - y0) * s)); cut = lambda z: z[b[1]:b[3], b[0]:b[2]]
    Ln, tn = psf(o, "wiener_nr"); Lr, tr = psf(o, "wiener_rec"); wr = reg if Lr == 0 else wiener_deblur(reg, motion_psf(Lr, tr), K=0.01)
    return [cut(reg), cut(wiener_deblur(reg, motion_psf(Ln, tn), K=0.01)), cut(gan(reg)), cut(gan(wr))]
own_rows("bl", pick_cars(b1), bl_own, ob, "method", ["identity", "wiener_nr", "deblurgan", "wiener_rec_gan"],
         lambda o: f"{info.loc[o, 'car']} · {lev[o]} blur")
cb = pd.read_csv(f"{CCPD}/ccpd_blur_ccpd_blur_test.csv"); ix = pd.read_csv(f"{PACK}/ccpd/index.csv")
def load_margin(sub, name):
    r = ix[(ix.subset == sub) & (ix.name == name)].iloc[0]; img = cv2.imread(f"{PACK}/ccpd/{sub}__{name[:-4]}.png")
    img = cv2.imdecode(cv2.imencode(".jpg", img)[1], 1); s = 188 / (r.bx1 - r.bx0)
    reg = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    b = [int(v * s) for v in (r.bx0, r.by0, r.bx1, r.by1)]; return reg, (lambda z: z[b[1]:b[3], b[0]:b[2]])
wcb = cb.pivot_table(index="name", columns="method", values="exact"); names = list(dict.fromkeys(ix[ix.subset == "blur"].name))
r_gan = [n for n in names if wcb.loc[n, "identity"] == 0 and wcb.loc[n, "deblurgan"] == 1]
r_brk = [n for n in names if wcb.loc[n, "identity"] == 1 and wcb.loc[n, "wiener_conf"] == 0]
for r, n in enumerate([r_gan[0], r_brk[0]]):
    reg, cut = load_margin("blur", n); rr = cb[cb.name == n].set_index("method"); gt = rr.plate_6.iloc[0]
    Ln, tn = map(int, rr.loc["wiener_nr", "psf"].split(",")); Lc, tc = map(int, rr.loc["wiener_conf", "psf"].split(","))
    outs = [cut(reg), cut(wiener_deblur(reg, motion_psf(Ln, tn), K=0.01)), cut(gan(reg)), cut(reg if Lc == 0 else wiener_deblur(reg, motion_psf(Lc, tc), K=0.01))]
    for c, x in enumerate(outs): save(f"bl_ccpd_{r}_{c}", x, p6(lread(x)), gt, own=False)
    meta[f"bl_ccpd_{r}"] = dict(label=f"CCPD-Blur · blur score {rr.blurriness.iloc[0]}")

# ======================= COMBINED =======================
oc = pd.read_csv(f"{OWN}/own_combined.csv"); wc = oc.pivot_table(index="original", columns="pipeline", values="exact")
qc = oc.drop_duplicates("original").set_index("original")
cvis = [o for o in wc.index if qc.loc[o, "box_quality"] != "estimated" and wc.loc[o, "E(gamma)"] == 1]
G = lambda x: enhance_lowlight(x, "gamma")
def cb_own(o):
    reg, (x0, y0, x1, y1) = region(o); bw = x1 - x0; s = 320 / bw; reg = cv2.resize(reg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = (int(x0 * s), int(y0 * s), int(x0 * s) + int(bw * s), int(y0 * s) + int((y1 - y0) * s)); cut = lambda z: z[b[1]:b[3], b[0]:b[2]]
    g = gan(reg); return [cut(reg), cut(G(reg)), cut(g), cut(G(g))]
cb_sel = [next(o for o in cvis if wc.loc[o, "gan->E(gamma)"] == 1)]; cb_sel += [next(o for o in cvis if wc.loc[o, "gan->E(gamma)"] == 0 and info.loc[o, "car"] != info.loc[cb_sel[0], "car"])]
own_rows("cb", cb_sel, cb_own, oc, "pipeline", ["identity", "E(gamma)", "gan only", "gan->E(gamma)"],
         lambda o: f"{info.loc[o, 'car']} · very dark + blur")
cc = pd.read_csv(f"{CCPD}/ccpd_combined_challenge.csv"); wcc = cc.pivot_table(index="name", columns="pipeline", values="exact")
names = list(dict.fromkeys(ix[ix.subset == "challenge"].name)); AG = lambda x: nlm(adaptive_gamma(x))
r1 = [n for n in names if wcc.loc[n, "identity"] == 0 and wcc.loc[n, "E(agnlm)"] == 1 and wcc.loc[n, "gan->E(agnlm)"] == 1]
r2 = [n for n in names if wcc.loc[n, "identity"] == 0 and wcc.loc[n, "gan"] == 1 and n not in r1]
for r, n in enumerate([r1[0], r2[0]]):
    reg, cut = load_margin("challenge", n); rr = cc[cc.name == n].iloc[0]; g = gan(reg)
    outs = [cut(reg), cut(AG(reg)), cut(g), cut(AG(g))]
    for c, x in enumerate(outs): save(f"cb_ccpd_{r}_{c}", x, p6(lread(x)), rr.plate_6, own=False)
    meta[f"cb_ccpd_{r}"] = dict(label=f"CCPD-Challenge · brightness {rr.brightness}, blur {rr.blurriness}")
json.dump(meta, open(f"{OUTD}/tiles.json", "w"), indent=1, ensure_ascii=False)
for k, v in meta.items():
    if "label" in v: print(k, v["label"], [meta[f"{k}_{c}"]["read"] + ("✓" if meta[f"{k}_{c}"]["ok"] else "✗") for c in range(4)])
