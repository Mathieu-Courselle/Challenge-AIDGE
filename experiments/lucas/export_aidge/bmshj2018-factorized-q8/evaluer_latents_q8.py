"""Cote sol : decode les latents produits par la carte (q8) et calcule les metriques du concours.

  python3 evaluer_latents_q8.py latents_flux.bin canaux_latents.json image1.png image2.png ...
          [--ckpt affine_q8.pth.tar] [--decodeur decodeur_sol_q8n128.pth.tar] [--png dossier]
- --decodeur : decodeur au sol renforce (decodeur_sol.py : g_s affine + post-traitement), meme taux.

- latents_flux.bin : sortie de ./locod-cpu --flux (NB_LATENTS x 4 x 4 float32 par image, dans l'ordre
  des fichiers donnes a la carte) ; canaux_latents.json : livre avec le binaire.
- Le modele (modele d'entropie + decodeur g_s) doit etre LE MEME que celui du codeur embarque :
  --ckpt affine_q8.pth.tar pour le modele affine, rien pour les poids CompressAI d'origine.
- Symboles : round(y - mediane) ; canaux morts : symbole 0. Taux = octets produits par le codeur
  entropique de CompressAI (EntropyBottleneck.compress) / 12 288 octets de l'image 64x64 RGB.
- PSNR par image sur [0, 1], SSIM fenetre uniforme 7x7 (comme skimage, data_range 1, moyenne des
  3 canaux) et gaussienne 11x11 ; PxS = PSNR moyen x SSIM moyen.
- --png : ecrit les images reconstruites (8 bits).
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_msssim import ssim as ssim_gauss

import modele_q8

torch.set_grad_enabled(False)
CKPT = modele_q8.ckpt_demande()
args = sys.argv[1:]
DOSSIER_PNG = None
DECODEUR = None
if "--decodeur" in args:
    i = args.index("--decodeur"); DECODEUR = args[i + 1]; del args[i:i + 2]
if "--png" in args:
    i = args.index("--png"); DOSSIER_PNG = args[i + 1]; del args[i:i + 2]
f_lat, f_canaux, images = args[0], args[1], args[2:]
net = modele_q8.charger(CKPT)
if DECODEUR:
    net = modele_q8.decodeur_sol(net, DECODEUR)
info = json.load(open(f_canaux))
actifs = info["canaux_actifs"]
med = net.entropy_bottleneck._get_medians().reshape(-1)
lat = np.fromfile(f_lat, np.float32)
assert lat.size == len(images) * len(actifs) * 16, \
    f"{lat.size} flottants pour {len(images)} images x {len(actifs)} canaux x 16 : nombre d'images ou de canaux faux"
lat = torch.from_numpy(lat.reshape(len(images), len(actifs), 4, 4))
X = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
                               for f in images]).transpose(0, 3, 1, 2).copy())


def ssim_unif(x, y):
    x, y = x.double(), y.double()
    f = lambda t: F.avg_pool2d(t, 7, stride=1)
    ux, uy = f(x), f(y); cn = 49.0 / 48.0
    vx = cn * (f(x * x) - ux * ux); vy = cn * (f(y * y) - uy * uy); vxy = cn * (f(x * y) - ux * uy)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))).mean(dim=(1, 2, 3)).float()


P, S, SG, O = [], [], [], []
for i in range(0, len(images), 128):
    ya = lat[i:i + 128]
    y = med.reshape(1, -1, 1, 1).repeat(len(ya), 1, 4, 4).clone()
    y[:, actifs] = ya
    octets = [len(s) for s in net.entropy_bottleneck.compress(y)]
    y_hat = torch.round(y - med.reshape(1, -1, 1, 1)) + med.reshape(1, -1, 1, 1)
    xh = net.g_s(y_hat).clamp(0, 1)
    xb = X[i:i + 128]
    P.append(-10 * torch.log10(((xh - xb) ** 2).mean(dim=(1, 2, 3))))
    S.append(ssim_unif(xh, xb)); SG.append(ssim_gauss(xh, xb, data_range=1.0, size_average=False))
    O.append(torch.tensor(octets, dtype=torch.float32))
    if DOSSIER_PNG:
        os.makedirs(DOSSIER_PNG, exist_ok=True)
        for k in range(len(ya)):
            a = (xh[k].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
            Image.fromarray(a).save(os.path.join(DOSSIER_PNG, os.path.basename(images[i + k])))
p, s, sg, o = (torch.cat(v).mean().item() for v in (P, S, SG, O))
print(f"{len(images)} images | modele : {CKPT or 'CompressAI origine'} | decodeur : {DECODEUR or 'g_s du modele'}")
print(f"taux de compression {100 * o / 12288:.2f} % ({o:.1f} octets / image, {8 * o / 4096:.3f} bpp)")
print(f"PSNR {p:.3f} dB | SSIM {s:.4f} (gaussien {sg:.4f}) | PSNR x SSIM {p * s:.3f} (gaussien {p * sg:.3f})")
