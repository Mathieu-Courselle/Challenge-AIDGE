"""
Verifie le decodeur PNG de locod-cpu : pour chaque PNG, le codeur est lance sur le PNG et sur la meme image
convertie en PPM par Pillow ; les deux latents.bin doivent etre identiques a l'octet pres.
Usage (dans Ubuntu, apres ./run_sim.sh aidge_locod/aidge_locod.c) :
    python3 aidge_locod/test_png.py ./build/aidge_locod-sim
"""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import sys, os, glob, subprocess, tempfile, random
import numpy as np
from PIL import Image

PROG = sys.argv[1]
T = tempfile.mkdtemp()

def lancer(img_path):
    out = os.path.join(T, "y.bin")
    if os.path.exists(out): os.remove(out)
    r = subprocess.run([PROG, img_path, out], capture_output=True, text=True)
    return (open(out, "rb").read() if r.returncode == 0 and os.path.exists(out) else None), r.stdout.strip().splitlines()[-1:]

def comparer(nom, im, **opts):
    png, ppm = os.path.join(T, "t.png"), os.path.join(T, "t.ppm")
    im.save(png, **opts)
    im.convert("RGB").save(ppm)
    a, _ = lancer(png); b, _ = lancer(ppm)
    ok = a is not None and a == b
    print(f"{'OK ' if ok else 'ECHEC'} {nom}")
    return ok

random.seed(0)
fichiers = random.sample(sorted(glob.glob(os.path.join(DATASET, "test", "*.png"))), 40)
ok = True
# 1) images du dataset, telles quelles (le PNG d'origine)
n_ok = 0
for f in fichiers:
    ppm = os.path.join(T, "d.ppm"); Image.open(f).convert("RGB").save(ppm)
    a, _ = lancer(f); b, _ = lancer(ppm)
    n_ok += (a is not None and a == b)
print(f"{'OK ' if n_ok == len(fichiers) else 'ECHEC'} dataset : {n_ok}/{len(fichiers)} PNG d'origine identiques au PPM")
ok &= n_ok == len(fichiers)

base = Image.open(fichiers[0]).convert("RGB")
ok &= comparer("RGB sans compression (blocs 'stored')", base, compress_level=0)
ok &= comparer("RGB compression rapide (niveau 1)", base, compress_level=1)
ok &= comparer("RGB compression maximale (niveau 9)", base, compress_level=9)
ok &= comparer("RGB optimise", base, optimize=True)
ok &= comparer("RGBA", base.convert("RGBA"))
ok &= comparer("gris (L)", base.convert("L"))
ok &= comparer("gris + alpha (LA)", base.convert("LA"))
ok &= comparer("palette (P)", base.convert("P", palette=Image.ADAPTIVE, colors=200))
bruit = Image.fromarray(np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8))
ok &= comparer("bruit aleatoire (incompressible)", bruit)

# 2) cas qui doivent etre refuses proprement
for nom, im, opts in [("taille 100x80", base.resize((100, 80)), {}),
                      ("16 bits", Image.fromarray(np.full((64, 64), 40000, np.uint16)), {})]:
    p = os.path.join(T, "r.png"); im.save(p, **opts)
    a, msg = lancer(p)
    print(f"{'OK ' if a is None else 'ECHEC'} refus attendu ({nom}) : {msg[0] if msg else ''}")
    ok &= a is None
p = os.path.join(T, "faux.png"); open(p, "wb").write(b"ceci n'est pas un png")
a, msg = lancer(p); print(f"{'OK ' if a is None else 'ECHEC'} refus attendu (faux fichier) : {msg[0] if msg else ''}"); ok &= a is None

print("\nBILAN :", "tout est OK" if ok else "ECHECS")
sys.exit(0 if ok else 1)
