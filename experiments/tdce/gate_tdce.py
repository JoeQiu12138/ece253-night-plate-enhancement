"""Luminance gate for TD-CE: use TD-CE only when the crop's mean luminance (188x48) < tau; tau tuned on CCPD validation
(val + val_extra, never used for training), applied to test. Also a confidence gate: TD-CE output only if LPRNet confidence
does not drop. Usage: python gate_tdce.py <eval.csv> <crop_luma.csv> [method]"""
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest
d = pd.read_csv(sys.argv[1]); lu = pd.read_csv(sys.argv[2]); M = sys.argv[3] if len(sys.argv) > 3 else "tdce"
key = ["split", "subset", "name"]
ex = d.pivot_table(index=key, columns="method", values="exact").reset_index()
cf = d.pivot_table(index=key, columns="method", values="confidence").reset_index()
ex = ex.merge(lu, on=key, how="left"); ex["cgain"] = cf[M].values - cf["identity"].values
val, test = ex[ex.split != "test"], ex[ex.split == "test"]
def g(df, tau): return np.where(df.crop_luma < tau, df[M], df["identity"])
taus = [0, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 256]
va = {t: g(val, t).mean() for t in taus}; tb = max(taus, key=lambda t: (va[t], -t))
print("val acc by tau:", {t: round(100 * v, 1) for t, v in va.items()})
def rep(name, e):
    i = test["identity"].values; f = int(((i == 0) & (e == 1)).sum()); b = int(((i == 1) & (e == 0)).sum())
    by = pd.Series(e, index=test.subset.values).groupby(level=0).mean().mul(100).round(1).to_dict()
    print(f"{name:28s} test {100 * e.mean():.2f}%  fixed {f} broken {b} p={binomtest(f, f + b).pvalue if f + b else 1:.2g}  {by}")
rep("identity", test["identity"].values); rep(M + " (always)", test[M].values)
rep(f"gate luma<{tb} (val-tuned)", g(test, tb))
cg = lambda df, dl: np.where(df.cgain > dl, df[M], df["identity"])
dls = [-1, -0.1, -0.05, 0, 0.05, 0.1]; vd = {dl: cg(val, dl).mean() for dl in dls}; db = max(dls, key=lambda x: (vd[x], x))
print("val acc by conf margin:", {k: round(100 * v, 1) for k, v in vd.items()})
rep(f"conf gate >{db} (val-tuned)", cg(test, db))
