"""Compare sur DataSet/test (1 248 images 64x64) les modeles pre-entraines de CompressAI (MSE) :
debit (bpp estime et octets reels du codeur entropique, latents y + hyperlatents z), PSNR, SSIM
(uniforme 7x7) et PSNR x SSIM, et calcul du CODEUR embarque (g_a + h_a) en MMAC."""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_factorized, bmshj2018_hyperprior, mbt2018_mean

torch.set_grad_enabled(False)
torch.set_num_threads(4)
test = sorted(glob.glob(os.path.join(DATASET, "test", "*.png")))
X = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
                               for f in test]).transpose(0, 3, 1, 2).copy())


def ssim_unif(x, y):
    x, y = x.double(), y.double()
    f = lambda t: F.avg_pool2d(t, 7, stride=1)
    ux, uy = f(x), f(y); cn = 49.0 / 48.0
    vx = cn * (f(x * x) - ux * ux); vy = cn * (f(y * y) - uy * uy); vxy = cn * (f(x * y) - ux * uy)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))).mean(dim=(1, 2, 3))


def mmac(mods, x):
    tot = [0]
    def hook(m, i, o):
        if isinstance(m, nn.Conv2d):
            tot[0] += o.numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
    hs = [m.register_forward_hook(hook) for mod in mods for m in mod.modules() if isinstance(m, nn.Conv2d)]
    y = mods[0](x)
    if len(mods) > 1:
        mods[1](torch.abs(y) if isinstance(net_courant, type(bmshj2018_hyperprior(1))) else y)
    for h in hs:
        h.remove()
    return tot[0] / 1e6


for nom, fab, qs in (("factorized", bmshj2018_factorized, (6, 7, 8)),
                     ("hyperprior", bmshj2018_hyperprior, (5, 6, 7, 8)),
                     ("mbt2018-mean", mbt2018_mean, (5, 6, 7, 8))):
    for q in qs:
        net = fab(quality=q, pretrained=True).eval(); net.update()
        net_courant = net
        mods = [net.g_a] + ([net.h_a] if hasattr(net, "h_a") else [])
        mac = mmac(mods, X[:1])
        P, S, R, O = [], [], [], []
        for i in range(0, len(X), 128):
            x = X[i:i + 128]; o = net(x); xh = o["x_hat"].clamp(0, 1)
            P.append(-10 * torch.log10(((xh - x) ** 2).mean(dim=(1, 2, 3)))); S.append(ssim_unif(xh, x))
            R.append(sum(-torch.log2(l).sum(dim=(1, 2, 3)) for l in o["likelihoods"].values()) / 4096)
            c = net.compress(x)
            O.append(torch.tensor([float(sum(len(s[k]) for s in c["strings"])) for k in range(len(x))]))
        p, s = torch.cat(P).mean().item(), torch.cat(S).mean().item()
        print(f"{nom:13s} q{q} : codeur {mac:6.1f} MMAC | {torch.cat(R).mean():.3f} bpp | taux {100 * torch.cat(O).mean() / 12288:5.2f} % | "
              f"PSNR {p:.3f} | SSIM {s:.4f} | PxS {p * s:.2f}", flush=True)
