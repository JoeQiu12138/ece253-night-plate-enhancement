"""Task-driven curve enhancement (TD-CE) for low-light plates (team =love).
A small Zero-DCE-style curve estimator is trained with the CTC loss of the FROZEN CCPD LPRNet, so the enhancement is
optimised for what the recognizer needs instead of for human-looking brightness. The last layer starts at zero, so the
model starts as the identity and only moves away from it where that lowers the recognition loss.
Training data: CCPD crops NOT in our test sample or validation set (all of ccpd_db + hash subsets of base/challenge/weather);
10% of them (hash) are held out for model selection. Usage: python tdce.py <project_root> <train94.pkl> <out.pt> [mode]
mode = curve (default, the enhancer) | finetune (upper bound: fine-tune LPRNet itself on the same data, no enhancer)."""
import sys, pickle, hashlib, time, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
ROOT, PKL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; MODE = sys.argv[4] if len(sys.argv) > 4 else "curve"
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
sys.path.insert(0, ROOT + "/third_party/lprnet")
from model.LPRNet import build_lprnet
CHARS = ['京','沪','津','渝','冀','晋','蒙','辽','吉','黑','苏','浙','皖','闽','赣','鲁','豫','鄂','湘','粤','桂','琼','川','贵','云','藏','陕','甘','青','宁','新',
         '0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z','I','O','-']
BLANK = len(CHARS) - 1; CI = {c: i for i, c in enumerate(CHARS)}
PROV = ["皖","沪","津","渝","冀","晋","蒙","辽","吉","黑","苏","浙","京","闽","赣","鲁","豫","鄂","湘","粤","桂","琼","川","贵","云","藏","陕","甘","青","宁","新","警","学","O"]
ADS = ['A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z','0','1','2','3','4','5','6','7','8','9','O']

def label(name):
    idx = list(map(int, name[:-4].split("-")[4].split("_")))
    s = [PROV[idx[0]]] + [ADS[i] for i in idx[1:]]
    return [CI.get(c, CI["O"]) for c in s], "".join(s[1:])

class CurveNet(nn.Module):
    """Per-pixel, per-channel LE-curve maps (Zero-DCE form x <- x + a*x*(1-x), n iterations) from a small CNN with a global-context branch."""
    def __init__(self, n=8, w=24):
        super().__init__(); self.n = n
        self.c1 = nn.Conv2d(3, w, 3, padding=1); self.c2 = nn.Conv2d(w, w, 3, padding=1); self.c3 = nn.Conv2d(w, w, 3, padding=2, dilation=2)
        self.g = nn.Linear(w + 3, w); self.c4 = nn.Conv2d(2 * w, w, 3, padding=1); self.out = nn.Conv2d(w, 3 * n, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def curves(self, x):
        h = F.relu(self.c1(x)); h = F.relu(self.c2(h)); h = F.relu(self.c3(h))
        g = F.relu(self.g(torch.cat([h.mean((2, 3)), x.mean((2, 3))], 1)))[:, :, None, None].expand_as(h)
        return torch.tanh(self.out(F.relu(self.c4(torch.cat([h, g], 1)))))
    def apply(self, x, a):
        for k in range(self.n): x = x + a[:, 3 * k:3 * k + 3] * x * (1 - x)
        return x.clamp(0, 1)
    def forward(self, x): a = self.curves(x); return self.apply(x, a), a

def to_lpr(x01):  # x in [0,1], BGR, N x 3 x 24 x 94 -> LPRNet normalisation
    return (x01 * 255 - 127.5) * 0.0078125

def decode(logits):
    idx = logits.argmax(1).numpy(); outs = []
    for row in idx:
        s, prev = [], None
        for i in row:
            if i != BLANK and i != prev: s.append(CHARS[i])
            prev = i
        outs.append("".join(s))
    return outs

def _forward_per_sample(self, x):
    """Same as LPRNet.forward, but the global-context normalisation (mean of f^2) is taken per sample instead of over the
    whole batch. Identical to the original at batch size 1 (how recognize() runs it); makes batched results batch-independent."""
    keep = []
    for i, layer in enumerate(self.backbone.children()):
        x = layer(x)
        if i in [2, 6, 13, 22]: keep.append(x)
    ctx = []
    for i, f in enumerate(keep):
        if i in [0, 1]: f = nn.AvgPool2d(kernel_size=5, stride=5)(f)
        if i in [2]: f = nn.AvgPool2d(kernel_size=(4, 10), stride=(4, 2))(f)
        ctx.append(f / (f ** 2).mean(dim=(1, 2, 3), keepdim=True))
    return torch.mean(self.container(torch.cat(ctx, 1)), dim=2)

def lprnet():
    m = build_lprnet(lpr_max_len=8, phase=False, class_num=len(CHARS), dropout_rate=0)
    m.load_state_dict(torch.load(ROOT + "/third_party/lprnet/weights/Final_LPRNet_model.pth", map_location="cpu", weights_only=True))
    m.forward = _forward_per_sample.__get__(m); return m

if __name__ == "__main__":
    recs = pickle.load(open(PKL, "rb"))
    X = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for _, _, b in recs]).astype(np.float32) / 255
    X = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()
    labs = [label(n) for _, n, _ in recs]; subs = np.array([s for s, _, _ in recs])
    isv = np.array([int.from_bytes(hashlib.sha256(("ECE253tdval|" + n).encode()).digest()[:8], "big") / 2**64 < 0.10 for _, n, _ in recs])
    tr, va = np.where(~isv)[0], np.where(isv)[0]
    print(f"train {len(tr)}  valid {len(va)}  subsets {dict(zip(*np.unique(subs, return_counts=True)))}", flush=True)
    lpr = lprnet(); enh = CurveNet() if MODE.startswith("curve") else None
    if MODE == "curve_bc":  # train through the ORIGINAL (batch-coupled) forward: more stable gradients; evaluation stays per-sample
        import types; _ps = lpr.forward; _orig = types.MethodType(type(lpr).forward, lpr)
    if MODE.startswith("curve"):
        lpr.eval(); [p.requires_grad_(False) for p in lpr.parameters()]; params = list(enh.parameters()); lr = 1e-3 if MODE == "curve_bc" else 3e-4
    else:
        lpr.train(); params = list(lpr.parameters()); lr = 1e-4
    opt = torch.optim.Adam(params, lr=lr); ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)

    def evaluate(idx):
        if enh: enh.eval()
        lpr.eval(); ok = []
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                b = idx[i:i + 256]; x = X[b]
                if enh: x = enh(x)[0]
                for j, p in zip(b, decode(lpr(to_lpr(x)))): ok.append(len(p) == 7 and p[1:] == labs[j][1])
        if not MODE.startswith("curve"): lpr.train()
        ok = np.array(ok); return ok.mean(), {s: ok[subs[idx] == s].mean() for s in np.unique(subs)}

    a0, s0 = evaluate(va); print(f"epoch 0 (identity) valid exact {a0:.4f} {s0}", flush=True)
    best, EP, BS, LAM = a0, (6 if MODE == "curve_bc" else 4), 64, 0.05; torch.save({"mode": ("curve" if MODE.startswith("curve") else MODE), "state": (enh or lpr).state_dict(), "valid": a0, "epoch": 0}, OUT)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * (len(tr) // BS))
    for ep in range(1, EP + 1):
        if enh: enh.train()
        perm = np.random.permutation(tr); t0 = time.time(); tot = 0
        for i in range(0, len(perm) - BS + 1, BS):
            b = perm[i:i + BS]; x = X[b]
            reg = torch.zeros(())
            if enh: x, a = enh(x); reg = LAM * (a ** 2).mean()
            lp = F.log_softmax((_orig if MODE == "curve_bc" else lpr)(to_lpr(x)), dim=1).permute(2, 0, 1)  # T x N x C
            tg = torch.tensor([c for j in b for c in labs[j][0]]); tl = torch.tensor([len(labs[j][0]) for j in b])
            loss = ctc(lp, tg, torch.full((len(b),), lp.shape[0], dtype=torch.long), tl) + reg
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); tot += loss.item()
        acc, sa = evaluate(va)
        print(f"epoch {ep} loss {tot / (len(perm) // BS):.4f} valid exact {acc:.4f} {sa} ({time.time() - t0:.0f}s)", flush=True)
        torch.save({"mode": "curve", "state": (enh or lpr).state_dict(), "valid": acc, "epoch": ep}, OUT + f".ep{ep}")
        if acc > best: best = acc; torch.save({"mode": ("curve" if MODE.startswith("curve") else MODE), "state": (enh or lpr).state_dict(), "valid": acc, "epoch": ep}, OUT)
    print("best valid", best)
