import json
T = json.load(open("tex/figs/tiles.json"))
def esc(s): return s.replace("_", "\\_").replace("···", "$\\cdots$").replace("#", "\\#").replace("&", "\\&")
COLS = {"ll": (["Input", "Gamma 0.6", "Zero-DCE", "Adapt.\\ $\\gamma\\!\\rightarrow\\!$NLM (ours)"], ["Input", "Gamma 0.6", "Zero-DCE", "TD-CE (ours)"]),
        "bl": (["Input", "Wiener, blind PSF", "DeblurGAN-v2", "Ours: OCR-PSF + GAN"], ["Input", "Wiener, blind PSF", "DeblurGAN-v2", "LPRNet-conf.\\ PSF"]),
        "cb": (["Input", "Enhance only ($\\gamma$)", "DeblurGAN-v2 only", "GAN $\\rightarrow$ $\\gamma$"], ["Input", "Enhance only (A$\\gamma$N)", "DeblurGAN-v2 only", "GAN $\\rightarrow$ A$\\gamma$N"])}
for key, (oc, cc) in COLS.items():
    L = ["\\setlength{\\tabcolsep}{2pt}\\renewcommand{\\arraystretch}{0.9}", "\\begin{tabular}{@{}r cccc@{}}"]
    for ds, cols, h, head in [("own", oc, "\\gridHo", "Own photos (RapidOCR)"), ("ccpd", cc, "\\gridHc", "CCPD (LPRNet)")]:
        L.append(f"\\multicolumn{{1}}{{@{{}}l}}{{\\scriptsize\\textbf{{{head}}}}} & " + " & ".join(f"\\scriptsize {c}" for c in cols) + " \\\\")
        for r in range(2):
            lab = esc(T[f"{key}_{ds}_{r}"]["label"]).split(" · ")
            cells = []
            for c in range(4):
                m = T[f"{key}_{ds}_{r}_{c}"]; mark = "\\checkmark" if m["ok"] else "$\\times$"
                col = "\\color{okgreen}" if m["ok"] else "\\color{gray}"
                cells.append(f"\\begin{{tabular}}{{@{{}}c@{{}}}}\\includegraphics[height={h}]{{figs/{key}_{ds}_{r}_{c}.png}}\\\\[-1pt]{{\\tiny{col} {mark} \\texttt{{{esc(m['read'])}}}}}\\end{{tabular}}")
            L.append(f"\\begin{{tabular}}{{@{{}}r@{{}}}}\\tiny {lab[0]}\\\\[-2pt]\\tiny {' '.join(lab[1:])}\\end{{tabular}} & " + " & ".join(cells) + " \\\\[1pt]")
    L.append("\\end{tabular}")
    open(f"tex/grid_{key}.tex", "w").write("\n".join(L))
print("ok")
