"""Crop-luminance gate for low-light enhancement (team =love).
gate(tau, M): apply enhancer M only when the plate crop's mean luminance (0-255, at 188x48) is below tau, else keep the input.
(tau, M) chosen on CCPD validation only, then applied to CCPD test. Prints how often the gate fires.
Usage: python crop_luma_gate.py   (needs ccpd_lowlight_candidates.csv and ccpd_crop_luma.csv in cwd)"""
import pandas as pd, numpy as np
from scipy.stats import binomtest
d = pd.read_csv("ccpd_lowlight_candidates.csv"); lu = pd.read_csv("ccpd_crop_luma.csv")
ex = d.pivot_table(index=["split", "subset", "name"], columns="method", values="exact").reset_index()
ex = ex.merge(lu, on=["split", "subset", "name"], how="left")
val = ex[ex.split != "test"]; test = ex[ex.split == "test"]
enh = ["gamma", "clahe", "clahe_gamma", "zero_dce", "adaptive_gamma", "adaptive_gamma->nlm"]
def acc(df, tau, m): return np.where(df.crop_luma < tau, df[m], df["identity"])
best = max(((acc(val, t, m).mean(), -t, t, m) for t in [0, 2.5, 5, 7.5, 10, 15, 20, 25, 30, 40, 60] for m in enh))
_, _, tau, m = best
e = acc(test, tau, m); i = test["identity"].values
f, br = int(((i == 0) & (e == 1)).sum()), int(((i == 1) & (e == 0)).sum())
print(f"val-chosen tau={tau}, method={m}; val acc {100*best[0]:.2f}% (identity {100*val.identity.mean():.2f}%)")
print(f"test: gate fires on {(test.crop_luma < tau).sum()}/{len(test)}; exact {100*e.mean():.2f}% vs identity {100*i.mean():.2f}%; fixed {f} broken {br}")
print("crop luminance median by subset (test):", test.groupby("subset").crop_luma.median().round(1).to_dict())
