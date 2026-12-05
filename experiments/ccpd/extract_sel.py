"""Single streaming pass over CCPD2019.tar (from stdin): record every member name and extract
(a) the 1,800 images of the seed-253 sample (names from results/metrics/baseline_official.csv) and
(b) extra validation images, chosen deterministically: sha256('ECE253val|'+name) < threshold, excluding (a)."""
import sys, tarfile, hashlib, os, pandas as pd
want = {}
d = pd.read_csv("/mnt/user-data/uploads/ece253-project/results/metrics/baseline_official.csv")
for r in d.itertuples(): want[os.path.basename(r.crop_path)] = (r.subset, r.split)
TH = {"ccpd_base": 0.00080, "ccpd_db": 0.032, "ccpd_challenge": 0.0032}
os.makedirs("files", exist_ok=True); lst = open("listing.txt", "w"); got = 0; extra = 0
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tf:
    for m in tf:
        lst.write(m.name + "\n")
        if not m.isfile(): continue
        parts = m.name.split("/"); 
        if len(parts) < 3: continue
        sub, name = parts[1], parts[-1]
        take = None
        if name in want and want[name][0] == sub: take = ("sample", sub)
        elif sub in TH and int.from_bytes(hashlib.sha256(("ECE253val|" + name).encode()).digest()[:8], "big") / 2**64 < TH[sub]:
            take = ("valextra", sub)
        if take:
            out = f"files/{take[0]}/{sub}/{name}"; os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "wb") as f: f.write(tf.extractfile(m).read())
            if take[0] == "sample": got += 1
            else: extra += 1
lst.close(); print("sample", got, "of", len(want), "valextra", extra)
