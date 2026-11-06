"""Tire N images du dataset (graine fixe), les enregistre en PNG RGB 64x64 pour locod-cpu.
Usage : python3 prep_locod4.py N [dossier_dataset] [graine=1]   -> board_data/png4/img4_0.png ...  et liste_png4.txt"""
import sys, os, glob, random
from PIL import Image, ImageOps
n = int(sys.argv[1])
d = sys.argv[2] if len(sys.argv) > 2 else "/mnt/c/Users/hugop/Downloads/DataSet/DataSet/test"
graine = int(sys.argv[3]) if len(sys.argv) > 3 else 1
f = sorted(glob.glob(os.path.join(d, "**", "*.png"), recursive=True))
choix = random.Random(graine).sample(f, n)
os.makedirs("board_data/png4", exist_ok=True)
with open("board_data/liste_png4.txt", "w") as l:
    for k, x in enumerate(choix):
        ImageOps.fit(Image.open(x).convert("RGB"), (64, 64), Image.LANCZOS).save("board_data/png4/img4_%d.png" % k)
        l.write(x + "\n")
        print(k, os.path.basename(x))
