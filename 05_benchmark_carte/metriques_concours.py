"""Metriques du concours Viveris / CNES pour CompressAI bmshj2018_factorized, qualites au choix, sur N images 64x64 du dataset.
  - duree de compression : mesuree sur la carte (pas ici)
  - taux de compression  : octets compresses / octets bruts (64x64x3 = 12288) en %
  - perte                : PSNR x SSIM (SSIM dans [0, 1], image RGB, donnees dans [0, 1])
  - modele               : nombre de parametres et memoire (float32 ; int8 = 1 octet par poids de convolution)
Usage (venv-cai actif, dans 05_benchmark_carte) :
    python3 metriques_concours.py [N=50] [qualites=3,4,5,6,7,8] [dossier_dataset]
Les poids des qualites 4 a 8 sont telecharges par CompressAI au premier appel (internet necessaire).
Deux SSIM sont calcules : 'uniforme 7x7' (skimage par defaut) et 'gaussien 11 sigma 1,5' (pytorch_msssim) ;
la valeur retenue par le concours n'est pas connue : regarder les deux."""
import sys, os, glob, random, math
import numpy as np
import torch
from PIL import Image, ImageOps
import compressai.zoo as zoo

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
QS = [int(q) for q in (sys.argv[2] if len(sys.argv) > 2 else "3,4,5,6,7,8").split(",")]
D = sys.argv[3] if len(sys.argv) > 3 else "/mnt/c/Users/hugop/Downloads/DataSet/DataSet/test"
files = sorted(glob.glob(os.path.join(D, "**", "*.png"), recursive=True))
choix = random.Random(1).sample(files, N)          # memes images que prep_locod4.py et le banc de la carte
imgs = [np.asarray(ImageOps.fit(Image.open(f).convert("RGB"), (64, 64), Image.LANCZOS), dtype=np.float32) / 255.0 for f in choix]

def _filtre(x, k):            # filtrage separable, bords "valides"
    from numpy.lib.stride_tricks import sliding_window_view as sw
    x = sw(x, len(k), axis=0); x = (x * k).sum(-1)
    x = sw(x, len(k), axis=1); return (x * k).sum(-1)
def ssim(a, b, gauss):
    if gauss:
        t = np.arange(11) - 5; k = np.exp(-t ** 2 / (2 * 1.5 ** 2)); k /= k.sum()
    else:
        k = np.ones(7) / 7
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    out = []
    for c in range(3):
        x, y = a[:, :, c].astype(np.float64), b[:, :, c].astype(np.float64)
        mx, my = _filtre(x, k), _filtre(y, k)
        sxx, syy, sxy = _filtre(x * x, k) - mx * mx, _filtre(y * y, k) - my * my, _filtre(x * y, k) - mx * my
        if not gauss:                                   # correction d'echantillon de skimage (n = 49)
            cov = 49.0 / 48.0; sxx, syy, sxy = sxx * cov, syy * cov, sxy * cov
        out.append((((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))).mean())
    return float(np.mean(out))
def psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b) ** 2)); return 99.0 if m == 0 else 10 * math.log10(1.0 / m)

print("%d images 64x64 RGB | brut = 12288 octets | seuils : duree <0,5 s (leg.), compression <30 %% (leg.), PSNR x SSIM >35 (leg.)" % N)
print("qual | param (M) | float32 (ko) | int8 (ko) | octets | taux  | bpp  | PSNR  | SSIM(7x7) | SSIM(gauss) | PSNRxSSIM(7x7) | PSNRxSSIM(gauss)")
for q in QS:
    net = zoo.bmshj2018_factorized(quality=q, pretrained=True).eval(); net.update(force=True)
    nparam = sum(p.numel() for n_, p in net.named_parameters() if "entropy_bottleneck" not in n_)
    nconv = sum(p.numel() for n_, p in net.named_parameters() if n_.endswith(".weight") and p.dim() == 4)
    ps, s7, sg, by = [], [], [], []
    for im in imgs:
        x = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            o = net.compress(x); r = net.decompress(o["strings"], o["shape"])["x_hat"].clamp(0, 1)
        rec = r[0].permute(1, 2, 0).numpy()
        by.append(sum(len(s) for s in o["strings"][0]))
        ps.append(psnr(im, rec)); s7.append(ssim(im, rec, False)); sg.append(ssim(im, rec, True))
    b = np.mean(by)
    print("%4d | %9.2f | %12.0f | %9.0f | %6.1f | %4.1f%% | %.3f | %5.2f | %9.4f | %11.4f | %14.2f | %16.2f" % (
        q, nparam / 1e6, nparam * 4 / 1024, (nconv + (nparam - nconv) * 4) / 1024, b, 100 * b / 12288, b * 8 / 4096,
        np.mean(ps), np.mean(s7), np.mean(sg), np.mean(ps) * np.mean(s7), np.mean(ps) * np.mean(sg)))
