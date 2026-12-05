"""Hero frames + compact dataset mosaic tiles for the deck (team =love). Plates pixelated (strangers' cars)."""
from fcommon import *
O = f"{HERE}/deck/tiles"
def fbox(o, f):
    s = f.shape[1] / info.loc[o, "W"]
    return tuple(int(v * s) for v in (info.loc[o, "X0"] + info.loc[o, "bx0"], info.loc[o, "Y0"] + info.loc[o, "by0"], info.loc[o, "X0"] + info.loc[o, "bx1"], info.loc[o, "Y0"] + info.loc[o, "by1"]))
have = info[info.bx0.notna()]
# hero: the garage scene of car01 (landscape), dark input vs adaptive gamma -> NLM
o = "IMG_1247.HEIC"; f = frame(o); bx = fbox(o, f)
cv2.imwrite(f"{O}/hero_in.jpg", mask_box(f, bx), [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(f"{O}/hero_out.jpg", mask_box(nlm(adaptive_gamma(f)), bx), [cv2.IMWRITE_JPEG_QUALITY, 92])
# mosaic tiles: 3 cars x 4 conditions, 4:3 crops around the plate
for car in ["car01", "car04", "car05"]:
    for k in ["ref", "dark", "blur", "darkblur"]:
        sub = have[(have.car == car) & (have.condition == k)]
        if sub.empty: print("missing", car, k); continue
        o = sub.index[0]; f = frame(o); bx = fbox(o, f); H, W = f.shape[:2]
        tw = min(W, int(H * 4 / 3)); th = int(tw * 3 / 4); cx, cy = (bx[0] + bx[2]) // 2, (bx[1] + bx[3]) // 2
        x0 = min(max(cx - tw // 2, 0), W - tw); y0 = min(max(cy - th // 2, 0), H - th)
        cv2.imwrite(f"{O}/ds_{car}_{k}.jpg", cv2.resize(mask_box(f, bx)[y0:y0 + th, x0:x0 + tw], (640, 480), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("ok", o)
