import pandas as pd
d = pd.read_csv("own_baseline.csv"); b = pd.read_csv("boxes_final.csv")[["original", "box_quality"]]
d = d.merge(b, on="original")
d["dark_level"] = d.mean_luma.apply(lambda v: "very dark (<1)" if v < 1 else ("dark (1-10)" if v < 10 else "normal"))
def agg(g): return pd.Series({"n": g.original.nunique(), "exact_%": round(100 * g.exact.mean(), 1), "CER": round(g.edit_errors.sum() / g.gt_len.sum(), 3)})
mo = ["identity", "gamma", "clahe", "clahe_gamma", "zero_dce"]
print("== identity, all conditions ==")
print(d[d.method == "identity"].groupby(["condition", "recognizer"]).apply(agg).to_string())
lo = d[d.condition.isin(["dark", "darkblur"])]
print("\n== low-light methods on dark / darkblur ==")
t = lo.groupby(["condition", "recognizer", "method"]).apply(agg).reset_index()
t["method"] = pd.Categorical(t.method, mo); print(t.sort_values(["condition", "recognizer", "method"]).to_string(index=False))
print("\n== dark only, by darkness and box quality ==")
dk = d[d.condition == "dark"]
t2 = dk.groupby(["box_quality", "recognizer", "method"]).apply(agg).reset_index(); t2["method"] = pd.Categorical(t2.method, mo)
print(t2.sort_values(["box_quality", "recognizer", "method"]).to_string(index=False))
t3 = dk.groupby(["dark_level", "recognizer", "method"]).apply(agg).reset_index(); t3["method"] = pd.Categorical(t3.method, mo)
print(t3.sort_values(["dark_level", "recognizer", "method"]).to_string(index=False))
