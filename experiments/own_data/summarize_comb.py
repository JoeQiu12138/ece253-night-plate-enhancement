import pandas as pd
from scipy.stats import binomtest
d = pd.read_csv("own_combined.csv")
def agg(g): return pd.Series({"n": g.original.nunique(), "exact_%": round(100 * g.exact.mean(), 1), "CER": round(g.edit_errors.sum() / g.gt_len.sum(), 3)})
order = ["identity", "wiener only", "gan only", "E(gamma)", "E(gamma)->wiener", "E(gamma)->gan", "wiener->E(gamma)", "gan->E(gamma)", "E(zdce)", "E(zdce)->gan", "gan->E(zdce)"]
for name, sub in [("all", d), ("plate visible (verified box)", d[d.box_quality == "verified"]), ("estimated box", d[d.box_quality == "estimated"])]:
    print("==", name); print(sub.groupby("pipeline").apply(agg).reindex(order).to_string())
p = d.pivot_table(index="original", columns="pipeline", values="exact")
for m in order[1:]:
    f = int(((p[m] == 1) & (p.identity == 0)).sum()); b = int(((p[m] == 0) & (p.identity == 1)).sum())
    print(m, "fixed", f, "broken", b, "p=%.3f" % (binomtest(f, f + b).pvalue if f + b else 1))
print("oracle", round(100 * p.max(axis=1).mean(), 1))
