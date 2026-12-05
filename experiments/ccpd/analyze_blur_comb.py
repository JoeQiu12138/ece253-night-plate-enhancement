"""Summaries for CCPD blur (CCPD-Blur test) and combined (CCPD-Challenge test) runs."""
import pandas as pd, numpy as np, sys
from scipy.stats import binomtest

def mcn(a, b):
    f = int(((a == 0) & (b == 1)).sum()); br = int(((a == 1) & (b == 0)).sum())
    p = binomtest(f, f + br).pvalue if f + br else 1.0
    return f, br, p

def table(df, key, ref="identity", groups=None):
    piv = df.pivot_table(index="name", columns=key, values="exact")
    cer = df.pivot_table(index="name", columns=key, values="edit_errors") / 6
    out = []
    for m in piv.columns:
        f, br, p = mcn(piv[ref], piv[m])
        row = dict(method=m, n=len(piv), exact=round(100 * piv[m].mean(), 2), cer=round(cer[m].mean(), 3),
                   fixed=f, broken=br, p=round(p, 4))
        if groups is not None:
            for g, idx in groups.items():
                row[g] = round(100 * piv.loc[piv.index.intersection(idx), m].mean(), 1)
        out.append(row)
    return pd.DataFrame(out).sort_values("exact", ascending=False)

lines = []
try:
    b = pd.read_csv("ccpd_blur_ccpd_blur_test.csv")
    meta = b.drop_duplicates("name").set_index("name")
    q = meta.blurriness.quantile([1/3, 2/3]).values
    groups = {f"blur<= {q[0]:.0f}": meta.index[meta.blurriness <= q[0]],
              f"mid": meta.index[(meta.blurriness > q[0]) & (meta.blurriness <= q[1])],
              f"blur> {q[1]:.0f}": meta.index[meta.blurriness > q[1]]}
    t = table(b, "method", groups=groups)
    lines += ["## CCPD-Blur test", t.to_markdown(index=False), "",
              "wiener_conf kept input on %d/%d" % ((b[b.method == "wiener_conf"].psf.astype(str).str.startswith("0,")).sum() if "psf" in b else -1, len(meta))]
    t.to_csv("ccpd_blur_results.csv", index=False)
except FileNotFoundError:
    lines.append("blur csv missing")
try:
    c = pd.read_csv("ccpd_combined_challenge.csv")
    meta = c.drop_duplicates("name").set_index("name")
    groups = {"dark(<60)": meta.index[meta.brightness < 60], "blurry(>=median)": meta.index[meta.blurriness >= meta.blurriness.median()]}
    t = table(c, "pipeline", groups=groups)
    lines += ["", "## CCPD-Challenge combined", t.to_markdown(index=False), "",
              "select chose: " + c[c.pipeline == "select(conf)"].chosen.value_counts().head(8).to_dict().__repr__()]
    t.to_csv("ccpd_combined_results.csv", index=False)
except FileNotFoundError:
    lines.append("combined csv missing")
print("\n".join(lines))
