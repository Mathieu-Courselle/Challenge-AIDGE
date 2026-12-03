"""Etude : quelle definition de PSNR x SSIM reproduit les chiffres de l'equipe ?
Chiffres de reference (equipe) : q3 flottant 23,25 (int8 23,22, carte 23,2) ; q8 flottant 35,82,
int8 35,59 (35,51 en SSIM gaussien), sur 200 images de test.
Calcule pour le g_a flottant de CompressAI (qualite 3 et 8) plusieurs variantes, sur plusieurs
sous-ensembles de DataSet/test.
Usage (Ubuntu) : . ~/aidge_project/venv_compressai/bin/activate && python3 etude_metriques.py
"""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import glob

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_factorized
from pytorch_msssim import ssim as ssim_gauss

torch.set_grad_enabled(False)
DATA = DATASET
test = sorted(glob.glob(f"{DATA}/test/*.png"))
X = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
                               for f in test]).transpose(0, 3, 1, 2).copy())


def ssim_unif(x, y):
    x, y = x.double(), y.double()
    f = lambda t: F.avg_pool2d(t, 7, stride=1)
    ux, uy = f(x), f(y)
    cn = 49.0 / 48.0
    vx = cn * (f(x * x) - ux * ux); vy = cn * (f(y * y) - uy * uy); vxy = cn * (f(x * y) - ux * uy)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    return s.mean(dim=(1, 2, 3)).float()


def luma(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def mesures(q):
    net = bmshj2018_factorized(quality=q, pretrained=True).eval()
    out = {k: [] for k in ("psnr", "psnr8", "mse", "ssu", "ssg", "ssu_y", "ssg_y", "ssu8")}
    for i in range(0, len(X), 128):
        x = X[i:i + 128]
        xh = net(x)["x_hat"].clamp(0, 1)
        x8 = torch.round(xh * 255) / 255
        mse = ((xh - x) ** 2).mean(dim=(1, 2, 3))
        out["mse"].append(mse)
        out["psnr"].append(-10 * torch.log10(mse))
        out["psnr8"].append(-10 * torch.log10(((x8 - x) ** 2).mean(dim=(1, 2, 3))))
        out["ssu"].append(ssim_unif(xh, x)); out["ssu8"].append(ssim_unif(x8, x))
        out["ssg"].append(ssim_gauss(xh, x, data_range=1.0, size_average=False))
        out["ssu_y"].append(ssim_unif(luma(xh), luma(x)))
        out["ssg_y"].append(ssim_gauss(luma(xh), luma(x), data_range=1.0, size_average=False))
    return {k: torch.cat(v).numpy().astype(np.float64) for k, v in out.items()}


rng = np.random.default_rng(0)
sous = {"200 premieres": np.arange(200), "200 au hasard (graine 0)": rng.choice(len(X), 200, replace=False),
        f"toutes ({len(X)})": np.arange(len(X))}
for q in (3, 8):
    m = mesures(q)
    print(f"=== qualite {q} (g_a flottant CompressAI)")
    for nom, idx in sous.items():
        g = {k: v[idx] for k, v in m.items()}
        p, p8 = g["psnr"].mean(), g["psnr8"].mean()
        pg = -10 * np.log10(g["mse"].mean())
        print(f"  {nom:26s} PSNR {p:.3f} (8 bits {p8:.3f}, global {pg:.3f}) | "
              f"PxS unif {p * g['ssu'].mean():.2f} gauss {p * g['ssg'].mean():.2f} | "
              f"luma : unif {p * g['ssu_y'].mean():.2f} gauss {p * g['ssg_y'].mean():.2f} | "
              f"8 bits unif {p8 * g['ssu8'].mean():.2f} | moyenne des produits {np.mean(g['psnr'] * g['ssu']):.2f} | "
              f"PSNR global x unif {pg * g['ssu'].mean():.2f}")
