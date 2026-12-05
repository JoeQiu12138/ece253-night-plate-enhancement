"""Confidence-margin gating for deblurring (team =love).
gate_X(delta): use method X only if LPRNet confidence rises by more than delta over the input, else keep the input.
delta is tuned on CCPD-Challenge validation (val_extra, disjoint from the test sample) and applied unchanged to CCPD-Blur test.
Usage: python analyze_blur_gate.py <val_csv> <test_csv>"""
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest

DELTAS = [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 1.01]
CANDS = ["deblurgan", "wiener_conf", "wiener_conf+gan"]

def wide(path):
    d = pd.read_csv(path)
    ex = d.pivot_table(index="name", columns="method", values="exact")
    cf = d.pivot_table(index="name", columns="method", values="confidence")
    ee = d.pivot_table(index="name", columns="method", values="edit_errors")
    return ex, cf, ee

def gated(ex, cf, ee, methods, delta):
    gain = pd.concat([cf[m] - cf["identity"] for m in methods], axis=1); gain.columns = methods
    best = gain.idxmax(axis=1); use = gain.max(axis=1) > delta
    pick = np.where(use, best, "identity")
    e = np.array([ex.loc[n, p] for n, p in zip(ex.index, pick)])
    c = np.array([ee.loc[n, p] for n, p in zip(ex.index, pick)]) / 6
    return e, c, use.mean()

def mcn(a, b):
    f = int(((a == 0) & (b == 1)).sum()); br = int(((a == 1) & (b == 0)).sum())
    return f, br, (binomtest(f, f + br).pvalue if f + br else 1.0)

val, test = wide(sys.argv[1]), wide(sys.argv[2])
rows = []
for name, ms in [(m, [m]) for m in CANDS] + [("select(all deblur)", CANDS)]:
    vacc = {d: gated(*val, ms, d)[0].mean() for d in DELTAS}
    dbest = max(DELTAS, key=lambda d: (vacc[d], d))  # ties -> larger margin (more conservative)
    e, c, fire = gated(*test, ms, dbest)
    f, br, p = mcn(test[0]["identity"].values, e)
    rows.append(dict(method=f"gate[{name}]", delta_from_val=dbest, val_exact=round(100 * vacc[dbest], 2),
                     val_identity=round(100 * val[0]["identity"].mean(), 2), test_exact=round(100 * e.mean(), 2),
                     test_cer=round(c.mean(), 3), fires_on=f"{100 * fire:.0f}%", fixed=f, broken=br, p=round(p, 4)))
out = pd.DataFrame(rows)
print("test identity: %.2f%%" % (100 * test[0]["identity"].mean()))
print(out.to_markdown(index=False))
out.to_csv("ccpd_blur_gate_results.csv", index=False)
