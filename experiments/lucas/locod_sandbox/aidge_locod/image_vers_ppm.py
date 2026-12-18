"""
Prepare une image pour le codeur : n'importe quelle image -> image 64x64 RGB, en PNG ou en PPM
(selon l'extension du fichier de sortie). Inutile pour un PNG deja en 64x64 : locod-cpu le lit directement.
Si l'image n'est pas en 64x64, elle est recadree au centre (carre) puis redimensionnee.

Usage : python3 image_vers_ppm.py photo.jpg [photo_64.png ou photo.ppm]
        python3 image_vers_ppm.py entree.npy [entree.bin]   (tableau float32 [1,3,64,64], ex. input.npy d'Aidge)
"""
import sys, os
import numpy as np

src = sys.argv[1]
if src.endswith(".npy"):
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + ".bin"
    a = np.load(src).astype(np.float32).reshape(3, 64, 64)
    a.tofile(dst)
    print(f"{dst} ecrit (3x64x64 float32)")
    sys.exit(0)

from PIL import Image
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + ".ppm"
img = Image.open(src).convert("RGB")
if img.size != (64, 64):
    w, h = img.size
    c = min(w, h)
    img = img.crop(((w - c) // 2, (h - c) // 2, (w - c) // 2 + c, (h - c) // 2 + c)).resize((64, 64), Image.BICUBIC)
    print(f"image {w}x{h} recadree et redimensionnee en 64x64")
img.save(dst, format="PPM" if dst.lower().endswith(".ppm") else None)   # .png -> PNG
print(f"{dst} ecrit (64x64)")
