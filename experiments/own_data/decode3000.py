import os, sys, pillow_heif
from PIL import Image, ImageOps
from concurrent.futures import ProcessPoolExecutor
pillow_heif.register_heif_opener()
SRC = sys.argv[1]
def one(f):
    out = "w3000/" + f.replace(".HEIC", ".png")
    if os.path.exists(out): return
    im = ImageOps.exif_transpose(Image.open(os.path.join(SRC, f))).convert("RGB")
    im.thumbnail((3000, 3000), Image.LANCZOS); im.save(out)
with ProcessPoolExecutor(4) as ex: list(ex.map(one, sorted(os.listdir(SRC))))
print(len(os.listdir("w3000")))
