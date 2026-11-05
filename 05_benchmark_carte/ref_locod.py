"""Prepare, pour N images de board_data/images.bin : les PNG 64x64 a envoyer a la carte et les latents de reference
(sortie flottante brute de g_a, sans mediane ni arrondi) calcules par PyTorch/CompressAI.
Usage : python3 ref_locod.py N        -> board_data/png/img0.png ... et board_data/ref_y.bin (N*3072 float32)"""
import sys, os
import numpy as np
from PIL import Image
import torch
import compressai.zoo as zoo
n = int(sys.argv[1])
raw = np.fromfile("board_data/images.bin", dtype=np.uint8)
assert raw.size >= n * 12288, "images.bin contient %d images seulement" % (raw.size // 12288)
raw = raw[: n * 12288].reshape(n, 3, 64, 64)
os.makedirs("board_data/png", exist_ok=True)
for k in range(n):
    Image.fromarray(raw[k].transpose(1, 2, 0)).save("board_data/png/img%d.png" % k)
net = zoo.bmshj2018_factorized(quality=3, pretrained=True).eval()
with torch.no_grad():
    y = net.g_a(torch.from_numpy(raw.astype(np.float32) / 255.0))
y.numpy().astype("<f4").tofile("board_data/ref_y.bin")
print(n, "images PNG et", y.numel(), "latents de reference ecrits dans board_data/")
