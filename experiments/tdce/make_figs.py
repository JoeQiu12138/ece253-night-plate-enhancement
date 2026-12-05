"""Figures for the TD-CE result (team =love). Usage: python make_figs.py <project_root> <data_dir>"""
import sys, os, numpy as np, pandas as pd, cv2, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT, DATA = sys.argv[1], sys.argv[2]; sys.argv = ["x", ROOT, "x", "x"]
from tdce import CurveNet, lprnet, to_lpr, decode
sys.path.insert(0, ROOT + "/src/preprocessing"); from learned_lowlight import ZeroDCE; from classical_lowlight import enhance_lowlight
k = ["split", "subset", "name"]
t = pd.read_csv("tdce_eval_final.csv"); c = pd.read_csv("../ccpd/ccpd_lowlight_candidates.csv"); lu = pd.read_csv("../ccpd/ccpd_crop_luma.csv")
a = pd.concat([c[k + ["method", "exact"]], t[t.method == "tdce"][k + ["method", "exact"]]]); a = a[a.split == "test"]
w = a.pivot_table(index=k, columns="method", values="exact").reset_index().merge(lu, on=k)
bins = ["<40", "40–60", "60–90", "≥90"]; w["bin"] = pd.cut(w.crop_luma, [0, 40, 60, 90, 256], labels=bins)
g = w.groupby("bin", observed=True)[["identity", "zero_dce", "tdce"]].mean() * 100; n = w.groupby("bin", observed=True).size()
# ---- chart: accuracy by plate brightness ----
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
S = [("identity", "No enhancement", "#a3a3a3"), ("zero_dce", "Zero-DCE", "#f47230"), ("tdce", "TD-CE (ours)", "#257de0")]
x = np.arange(len(bins)); bw = 0.26
for i, (m, lab, col) in enumerate(S):
    bars = ax.bar(x + (i - 1) * (bw + 0.02), g[m].values, bw, color=col, label=lab, zorder=3)
    for b, v in zip(bars, g[m].values): ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color="#333333")
ax.set_xticks(x, [f"{b}\n(n={n[b]})" for b in bins]); ax.set_xlabel("Plate-crop mean luminance (0–255)", color="#555555")
ax.set_ylabel("Exact plate accuracy (%)", color="#555555"); ax.set_ylim(0, 48)
ax.grid(axis="y", color="#e6e6e6", zorder=0); [ax.spines[s].set_visible(False) for s in ["top", "right", "left"]]; ax.tick_params(length=0)
ax.legend(frameon=False, loc="upper left", fontsize=9, ncol=3); ax.set_title("CCPD test (1,693): TD-CE helps most on the darkest plates", loc="left", fontsize=11)
plt.tight_layout(); plt.savefig("fig/tdce_by_brightness.png"); plt.close()
# ---- examples: dark test plates TD-CE fixes ----
lab = pd.read_csv(f"{DATA}/labels_official.csv", dtype=str); lab["name"] = lab.crop_path.map(os.path.basename)
ex = w[(w.crop_luma < 40) & (w.identity == 0) & (w.tdce == 1) & (w.subset == "ccpd_db")].sort_values("crop_luma").iloc[::4].head(5)
net = CurveNet(); net.load_state_dict(torch.load("tdce_bc.pt", weights_only=False)["state"]); net.eval(); lpr = lprnet().eval(); zd = ZeroDCE()
def read(img94):
    with torch.no_grad(): return decode(lpr(to_lpr(torch.from_numpy(img94.astype(np.float32) / 255).permute(2, 0, 1)[None])))[0]
cols = ["Input", "Gamma 0.6", "Zero-DCE", "TD-CE (ours)"]
fig, axs = plt.subplots(len(ex), 4, figsize=(9, 1.25 * len(ex)), dpi=200)
for r, row in enumerate(ex.itertuples()):
    L = lab[(lab.name == row.name) & (lab.subset == row.subset)].iloc[0]
    im = cv2.resize(cv2.imread(os.path.join(DATA, L.crop_path.split("data/", 1)[1])), (188, 48), interpolation=cv2.INTER_AREA)
    with torch.no_grad():
        x94 = torch.from_numpy(cv2.resize(im, (94, 24)).astype(np.float32) / 255).permute(2, 0, 1)[None]
        a_ = torch.nn.functional.interpolate(net.curves(x94), size=(48, 188), mode="bilinear", align_corners=False)
        td = (net.apply(torch.from_numpy(im.astype(np.float32) / 255).permute(2, 0, 1)[None], a_)[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    outs = [im, enhance_lowlight(im, "gamma"), zd.enhance(im), td]
    with torch.no_grad(): td_read = decode(lpr(to_lpr(net(x94)[0])))[0]  # exactly the evaluated path (float output, no rounding)
    reads = [read(cv2.resize(o, (94, 24))) for o in outs[:3]] + [td_read]
    for j, (o, p) in enumerate(zip(outs, reads)):
        ok = len(p) == 7 and p[1:] == L.plate_6; ax = axs[r, j]; ax.imshow(cv2.cvtColor(o, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(("✓ " if ok else "✗ ") + (p[1:] if p else "(none)"), fontsize=8, color="#1b64be" if ok else "#888888")
        if r == 0: ax.set_title(cols[j], fontsize=9)
    axs[r, 0].set_ylabel(f"GT {L.plate_6}\nluma {row.crop_luma:.0f}", fontsize=7, rotation=0, ha="right", va="center")
plt.tight_layout(); plt.savefig("fig/tdce_examples.png"); plt.close(); print(g.round(1)); print(n)
