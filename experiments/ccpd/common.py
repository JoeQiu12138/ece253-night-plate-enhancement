"""Shared pieces for the CCPD final experiments (team =love): frozen LPRNet with a confidence score, scoring, enhancers."""
import sys, numpy as np, cv2, torch
torch.set_num_threads(1); cv2.setNumThreads(1)
ROOT = sys.argv[1]
sys.path.insert(0, ROOT + "/src/preprocessing"); sys.path.insert(0, ROOT + "/third_party/lprnet")
from model.LPRNet import build_lprnet
from classical_lowlight import enhance_lowlight
CHARS = ['京','沪','津','渝','冀','晋','蒙','辽','吉','黑','苏','浙','皖','闽','赣','鲁','豫','鄂','湘','粤','桂','琼','川','贵','云','藏','陕','甘','青','宁','新',
         '0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z','I','O','-']
BLANK = len(CHARS) - 1
lpr = build_lprnet(lpr_max_len=8, phase=False, class_num=len(CHARS), dropout_rate=0)
lpr.load_state_dict(torch.load(ROOT + "/third_party/lprnet/weights/Final_LPRNet_model.pth", map_location="cpu", weights_only=True)); lpr.eval()

@torch.inference_mode()
def recognize(img):
    """Greedy CTC decode + confidence = mean max-probability over the frames that emit a character (0 if none)."""
    x = (cv2.resize(img, (94, 24)).astype(np.float32) - 127.5) * 0.0078125
    prob = torch.softmax(lpr(torch.from_numpy(np.transpose(x, (2, 0, 1)).copy()).unsqueeze(0))[0], dim=0)  # C x T
    mx, idx = prob.max(0); idx = idx.tolist(); out, prev, conf = [], None, []
    for t, i in enumerate(idx):
        if i != BLANK: conf.append(float(mx[t]))
        if i != BLANK and i != prev: out.append(CHARS[i])
        prev = i
    return "".join(out), (float(np.mean(conf)) if conf else 0.0)

def ed(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(c[-1] + 1, p[j] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]

def score(pred, plate6):
    p6 = pred[1:] if pred else ""
    return int(len(pred) == 7 and p6 == plate6), ed(p6, plate6)

def gamma_y(img, g):
    y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb); f = y[..., 0].astype(np.float32) / 255
    y[..., 0] = np.clip(255 * f ** g, 0, 255).astype(np.uint8); return cv2.cvtColor(y, cv2.COLOR_YCrCb2BGR)
def adaptive_gamma(img, target=0.40):
    mu = max(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() / 255, 1e-3)
    return gamma_y(img, float(np.clip(np.log(target) / np.log(mu), 0.15, 1.0)))
def nlm(img, h=7): return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
