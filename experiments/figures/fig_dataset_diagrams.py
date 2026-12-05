"""Dataset mosaic (our photos) + block diagrams (team =love)."""
from fcommon import *
from matplotlib.patches import FancyBboxPatch
# ---------- D1: our dataset, 4 conditions x 5 cars ----------
conds = [("ref", "Reference\n(well lit, still)"), ("dark", "Dark\n(short exposure)"), ("blur", "Motion blur\n(phone moving)"), ("darkblur", "Dark + blur")]
have = info[info.bx0.notna()]
cars = [c for c in sorted(have.car.unique()) if all(((have.car == c) & (have.condition == k)).any() for k, _ in conds[:3])][:5]
for kind, out in OUTS.items():
    fig, axs = plt.subplots(len(conds), len(cars), figsize=(len(cars) * 2.1 + 1.2, len(conds) * 1.75), dpi=200, squeeze=False)
    for i, (k, lab) in enumerate(conds):
        for j, c in enumerate(cars):
            ax = axs[i, j]; ax.axis("off"); sub = have[(have.car == c) & (have.condition == k)]
            if sub.empty: ax.text(0.5, 0.5, "—", ha="center", va="center", color="#999999"); continue
            o = sub.index[0]; f = frame(o); s = f.shape[1] / info.loc[o, "W"]
            bx = tuple(int(v * s) for v in (info.loc[o, "X0"] + info.loc[o, "bx0"], info.loc[o, "Y0"] + info.loc[o, "by0"], info.loc[o, "X0"] + info.loc[o, "bx1"], info.loc[o, "Y0"] + info.loc[o, "by1"]))
            # centre-crop to 4:3 landscape so portrait and landscape shots line up
            H, W = f.shape[:2]; th = int(W * 0.75) if W > H else int(W * 0.75)
            cy = min(max((bx[1] + bx[3]) // 2, th // 2), H - th // 2) if H > th else H // 2; y0 = max(0, cy - th // 2)
            show = mask_box(f, bx) if kind == "slides" else f
            ax.imshow(cv2.cvtColor(show[y0:y0 + th], cv2.COLOR_BGR2RGB))
            ax.text(0.02, 0.04, f"luma {info.loc[o, 'mean_luma']:.1f}", transform=ax.transAxes, fontsize=6.5, color="white", bbox=dict(fc="black", alpha=0.45, lw=0, pad=1.5))
            if i == 0: ax.set_title(c, fontsize=8, color="#555555")
        axs[i, 0].text(-0.08, 0.5, lab, transform=axs[i, 0].transAxes, ha="right", va="center", fontsize=9, color=INK)
    n = info.groupby("condition").size()
    fig.suptitle(f"Our dataset: 14 cars, 131 iPhone photos, one night  ·  ref {n.get('ref', 0)} · dark {n.get('dark', 0)} · blur {n.get('blur', 0)} · dark+blur {n.get('darkblur', 0)}",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0.06, 0, 1, 0.95)); fig.savefig(f"{out}/D1_own_dataset_mosaic.png", bbox_inches="tight", pad_inches=0.1); plt.close(fig)

# ---------- block diagrams ----------
def box(ax, x, y, w, h, text, fc="#f3f6fb", ec="#7f9cc4", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal")
def arrow(ax, x0, y0, x1, y1, text=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.2))
    if text: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, text, ha="center", fontsize=7.5, color="#555555")
fig, ax = plt.subplots(figsize=(11, 2.9), dpi=200); ax.set_xlim(0, 11); ax.set_ylim(0, 2.9); ax.axis("off")
box(ax, 0.1, 1.0, 1.6, 0.9, "Camera frame\n(night street /\ngarage)")
box(ax, 2.1, 1.0, 1.6, 0.9, "Plate\nlocalization\n(crop)")
box(ax, 4.1, 0.75, 2.6, 1.4, "Artifact reduction\n(our study)\nlow light · motion blur", fc="#e3eefc", ec="#257de0", bold=True)
box(ax, 7.1, 1.0, 1.7, 0.9, "Frozen recognizer\nLPRNet (CCPD)\nRapidOCR (US)")
box(ax, 9.2, 1.0, 1.7, 0.9, "Plate string\n→ exact match\n→ CER")
for a, b in [(1.7, 2.1), (3.7, 4.1), (6.7, 7.1), (8.8, 9.2)]: arrow(ax, a, 1.45, b, 1.45)
ax.text(5.4, 0.35, "System metric: exact plate accuracy (all characters right) + character error rate;\nper-image fixed / broken counts vs. no processing (McNemar test)", ha="center", fontsize=8, color="#555555")
ax.text(5.4, 2.55, "The recognizer is never retrained: we only change what it sees", ha="center", fontsize=9.5, color=INK)
for out in OUTS.values(): fig.savefig(f"{out}/S2_system_block_diagram.png", bbox_inches="tight", pad_inches=0.1)
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 3.4), dpi=200); ax.set_xlim(0, 11); ax.set_ylim(0, 3.4); ax.axis("off")
box(ax, 0.1, 1.25, 1.5, 0.9, "Plate crop")
box(ax, 2.0, 1.25, 1.9, 0.9, "Mean luminance\nof the crop", fc="#fff6e0", ec="#d28e05")
box(ax, 4.6, 2.35, 2.7, 0.8, "< 5 (almost black)\nadaptive γ → NLM denoise", fc="#e3eefc", ec="#257de0")
box(ax, 4.6, 1.3, 2.7, 0.8, "5 – 60 (dim)\nTD-CE (learned for the recognizer)", fc="#e3eefc", ec="#257de0")
box(ax, 4.6, 0.25, 2.7, 0.8, "≥ 60 (well lit)\nno enhancement", fc="#f2f2f2", ec="#999999")
box(ax, 7.8, 1.25, 1.5, 0.9, "Deblur gate\n(conf. margin δ)", fc="#fff6e0", ec="#d28e05")
box(ax, 9.6, 1.25, 1.3, 0.9, "Recognizer")
arrow(ax, 1.6, 1.7, 2.0, 1.7)
for y in (2.75, 1.7, 0.65): arrow(ax, 3.9, 1.7, 4.6, y)
for y in (2.75, 1.7, 0.65): arrow(ax, 7.3, y, 7.8, 1.7)
arrow(ax, 9.3, 1.7, 9.6, 1.7)
ax.text(5.95, 3.28, "Final system: decide WHETHER to process before deciding HOW (thresholds and δ tuned on CCPD validation only)", ha="center", fontsize=9, color=INK)
for out in OUTS.values(): fig.savefig(f"{out}/S7_final_system_router.png", bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
print("done", cars)
