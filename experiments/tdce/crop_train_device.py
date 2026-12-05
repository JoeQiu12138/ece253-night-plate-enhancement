"""Crop CCPD training plates (team =love): all of ccpd_db plus hash-chosen subsets of base/challenge/weather,
excluding every image in the test sample and validation set. Tight crop (10% pad), 188x48, JPEG q95. Resumable.
Ran on the laptop against Downloads/CCPD2019; the crops were then packed at 94x24 (JPEG q95) into train94.pkl."""
import os, sys, hashlib, csv, cv2
from multiprocessing import Pool
SRC = os.path.expanduser("~/mnt/Downloads/CCPD2019"); OUT = os.path.expanduser("~/mnt/Downloads/ccpd_train_crops")
RES = os.path.expanduser("~/mnt/ECE253/ece253-project/results/ccpd_final/results")
excl = set()
for f in ["labels_official.csv", "labels_val.csv"]:
    for r in csv.DictReader(open(f"{RES}/{f}", encoding="utf-8")): excl.add(os.path.basename(r["crop_path"]))
FRAC = {"ccpd_db": 1.0, "ccpd_base": 0.016, "ccpd_challenge": 0.06, "ccpd_weather": 0.1}
def h(name): return int.from_bytes(hashlib.sha256(("ECE253train|" + name).encode()).digest()[:8], "big") / 2**64
jobs = []
for sub, fr in FRAC.items():
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)
    for n in os.listdir(f"{SRC}/{sub}"):
        if n.endswith(".jpg") and n not in excl and h(n) < fr and not os.path.exists(f"{OUT}/{sub}/{n}"): jobs.append((sub, n))
def work(j):
    sub, n = j
    try:
        f = n[:-4].split("-"); (x1, y1), (x2, y2) = [tuple(map(int, p.split("&"))) for p in f[2].split("_")]
        img = cv2.imread(f"{SRC}/{sub}/{n}"); H, W = img.shape[:2]; bw, bh = x2 - x1, y2 - y1
        c = img[max(0, int(y1 - .1 * bh)):min(H, int(y2 + .1 * bh)), max(0, int(x1 - .1 * bw)):min(W, int(x2 + .1 * bw))]
        cv2.imwrite(f"{OUT}/{sub}/{n}", cv2.resize(c, (188, 48), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95]); return 1
    except Exception:
        return 0
lim = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9
with Pool(4) as p: done = sum(p.map(work, jobs[:lim], chunksize=32))
print("remaining before", len(jobs), "done", done)
