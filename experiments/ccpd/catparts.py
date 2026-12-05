"""Write staged CCPD pieces (100 MB each) to stdout in order, waiting until each piece is complete."""
import os, sys, time
D = "/mnt/user-data/uploads/Downloads/ccpd_p100"; P = 104857600; TOTAL = 13164924944
names = [(f"p{i:02d}_{j}", P) for i in range(31) for j in range(4)]
last = TOTAL - P * len(names); names += [("p31_0", P), ("p31_1", last - P)]
assert sum(s for _, s in names) == TOTAL
out = sys.stdout.buffer
for n, want in names:
    p = f"{D}/{n}"
    while not (os.path.exists(p) and os.path.getsize(p) == want): time.sleep(2)
    with open(p, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b: break
            out.write(b)
    if len(sys.argv) > 1 and sys.argv[1] == "--delete": os.remove(p)
out.flush()
