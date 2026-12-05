"""Derived low-light methods from ccpd_lowlight_candidates.csv (team =love). Everything tuned on validation only.
- select(conf): per image, the candidate with the highest LPRNet confidence (ties -> identity).
- gate(tau, M): apply enhancer M only when CCPD brightness < tau; (tau, M) chosen on validation.
- gate+select: below tau, choose among enhancers by confidence; above tau, identity. tau chosen on validation."""
import pandas as pd, numpy as np
from scipy.stats import binomtest
d = pd.read_csv("ccpd_lowlight_candidates.csv")
key = ["split", "subset", "name"]
base = ["identity", "gamma", "clahe", "clahe_gamma", "zero_dce"]; new = ["adaptive_gamma", "adaptive_gamma->nlm"]; enh = [m for m in base + new if m != "identity"]
W = d.pivot_table(index=key + ["brightness"], columns="method", values=["exact", "edit_errors", "confidence"]).reset_index()
_unused = None and d.pivot_table(index=key + ["brightness"], columns="method", values=["exact", "edit_errors", "confidence"]).reset_index()
def col(v, m): return W[(v, m)]
def pick(mask_methods, idx=None):
    conf = np.stack([col("confidence", m).values for m in mask_methods], 1)
    if "identity" in mask_methods: conf[:, mask_methods.index("identity")] += 1e-9
    return np.array(mask_methods)[conf.argmax(1)]
W["sel_all"] = pick(["identity"] + enh)
W["sel_base"] = pick(base)
def val_of(chosen, v="exact"): return np.array([W.loc[i, (v, c)] for i, c in enumerate(chosen)])
isval = W.split.isin(["val", "val_extra"]).values; istest = (W.split == "test").values
best = None
for tau in range(5, 256, 5):
    for m in enh:
        ch = np.where(W.brightness < tau, m, "identity"); acc = val_of(ch)[isval].mean()
        if best is None or acc > best[0]: best = (acc, tau, m)
W["gate"] = np.where(W.brightness < best[1], best[2], "identity")
bs = None
for tau in range(5, 256, 5):
    ch = np.where(W.brightness < tau, pick(enh), "identity"); acc = val_of(ch)[isval].mean()
    if bs is None or acc > bs[0]: bs = (acc, tau)
W["gate_sel"] = np.where(W.brightness < bs[1], pick(enh), "identity")
print(f"gate chosen on val: tau={best[1]} method={best[2]} (val acc {best[0]:.3f}); gate+select tau={bs[1]} (val acc {bs[0]:.3f})")
rows = []
T = W[istest]
for name in base + new + ["sel_base", "sel_all", "gate", "gate_sel"]:
    ch = np.array([name] * len(W)) if name in base + new else W[name].values
    ex, ee = val_of(ch), val_of(ch, "edit_errors")
    for sub in ["all", "ccpd_base", "ccpd_db", "ccpd_blur", "ccpd_challenge"]:
        msk = istest & ((W.subset == sub).values if sub != "all" else True)
        idv = W[("exact", "identity")].values
        f = int(((ex == 1) & (idv == 0) & msk).sum()); b = int(((ex == 0) & (idv == 1) & msk).sum())
        rows.append(dict(method=name, subset=sub, n=int(msk.sum()), exact=round(100 * ex[msk].mean(), 2), CER=round(ee[msk].sum() / (6 * msk.sum()), 4),
                         fixed=f, broken=b, p=round(binomtest(f, f + b).pvalue, 4) if f + b else 1.0))
R = pd.DataFrame(rows); R.to_csv("ccpd_lowlight_results.csv", index=False)
print(R.pivot_table(index="method", columns="subset", values="exact").reindex(base + new + ["sel_base", "sel_all", "gate", "gate_sel"]).to_string())
print(R[R.subset == "all"][["method", "exact", "CER", "fixed", "broken", "p"]].to_string(index=False))
# darkness bins on DB
db = T[T.subset == "ccpd_db"]
for lo, hi in [(0, 25), (25, 40), (40, 100), (100, 256)]:
    m = (db.brightness >= lo) & (db.brightness < hi)
    out = {k: round(100 * (db[("exact", k)][m]).mean(), 1) for k in ["identity", "gamma", "clahe", "zero_dce", "adaptive_gamma", "adaptive_gamma->nlm"]}
    print(f"DB brightness [{lo},{hi}) n={int(m.sum())}", out)
