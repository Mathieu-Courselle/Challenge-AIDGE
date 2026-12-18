"""Decodeur au sol renforce, pour le codeur q8 elague a 128 canaux (livre_q8n128.pth.tar).

Le CODEUR embarque et le modele d'entropie sont FIGES (binaire, taux et duree inchanges) : les latents
de chaque image sont calcules une fois avec exactement le calcul int8 de la carte (conv0 entiere,
activations int8 par canal, poids int8, centile 99,99 sur 1 000 images, comme gen_ga_locod.py), puis
quantifies en symboles round(y - mediane). Seul le sol est entraine :
  - le decodeur g_s (affine) ;
  - un post-traitement residuel x' = x + f(x), f : 3 -> 48 canaux, 6 convolutions 3x3 (LeakyReLU).
Perte : - moyenne(PSNR x SSIM) (SSIM uniforme 7x7). Apprentissage : DataSet/train (moins 600 images de
validation) ; choix du meilleur sur la validation ; DataSet/test n'est utilise que pour la mesure finale.

Usage (Ubuntu) : python3 decodeur_sol.py [epoques]   -> decodeur_sol_q8n128.pth.tar
"""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import glob
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import modele_q8

torch.manual_seed(0)
torch.set_num_threads(20)
E = int(sys.argv[1]) if len(sys.argv) > 1 else 10
CKPT = "livre_q8n128.pth.tar"
SORTIE = "decodeur_sol_q8n128.pth.tar"
DATA = DATASET
net = modele_q8.charger(CKPT)
ga = net.g_a
med = net.entropy_bottleneck._get_medians().reshape(1, -1, 1, 1).detach()


def charger(files):
    return torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
                                      for f in files]).transpose(0, 3, 1, 2).copy())


train = sorted(glob.glob(f"{DATA}/train/*.png"))
test = sorted(glob.glob(f"{DATA}/test/*.png"))
idx_val = np.random.default_rng(1).choice(len(train), 600, replace=False)
idx_app = np.setdiff1d(np.arange(len(train)), idx_val)
APP, VAL, TST = charger([train[i] for i in idx_app]), charger([train[i] for i in idx_val]), charger(test)
CAL = charger([train[i] for i in np.random.default_rng(0).choice(len(train), 1000, replace=False)])


# ---- codeur int8 de la carte (meme schema que gen_ga_locod.py)
def gdn(h, m):
    return h / torch.sqrt(F.conv2d(h * h, m.gamma_reparam(m.gamma)[:, :, None, None], m.beta_reparam(m.beta)))


with torch.no_grad():
    s_act, h = [], F.conv2d(CAL, ga[0].weight, ga[0].bias, stride=2, padding=2)
    for k in range(3):
        h = gdn(h, ga[2 * k + 1])
        a = h.abs().permute(1, 0, 2, 3).reshape(h.shape[1], -1).numpy()
        s_act.append(torch.from_numpy(np.maximum(np.percentile(a, 99.99, axis=1) / 127.0, 1e-8).astype(np.float32)))
        if k < 2:
            h = F.conv2d(h, ga[2 * k + 2].weight, ga[2 * k + 2].bias, stride=2, padding=2)
    del h, a
    W0 = ga[0].weight
    s0 = (W0.abs().reshape(W0.shape[0], -1).max(1)[0] / 32767.0)
    W0Q = torch.round(W0 / s0[:, None, None, None]).double()
    WQ, SW = [], []
    for k in range(3):
        w2 = ga[2 * k + 2].weight * s_act[k][None, :, None, None]
        sw = w2.abs().reshape(w2.shape[0], -1).max(1)[0] / 127.0
        WQ.append(torch.clamp(torch.round(w2 / sw[:, None, None, None]), -127, 127).double()); SW.append(sw)


def symboles(x):
    """Latents quantifies y_hat (round(y - mediane) + mediane) du codeur int8 de la carte."""
    with torch.no_grad():
        out = []
        for i in range(0, len(x), 256):
            xb = x[i:i + 256]
            acc = F.conv2d(torch.round(xb.double() * 255.0), W0Q, stride=2, padding=2).float()
            h = acc * (s0 / 255.0)[None, :, None, None] + ga[0].bias[None, :, None, None]
            for k in range(3):
                h = gdn(h, ga[2 * k + 1])
                a = torch.clamp(torch.round(h / s_act[k][None, :, None, None]), -127, 127)
                acc = F.conv2d(a.double(), WQ[k], stride=2, padding=2).float()
                h = acc * SW[k][None, :, None, None] + ga[2 * k + 2].bias[None, :, None, None]
            out.append(torch.round(h - med) + med)
        return torch.cat(out)


t0 = time.time()
Y_APP, Y_VAL, Y_TST = symboles(APP), symboles(VAL), symboles(TST)
print(f"latents int8 calcules ({time.time() - t0:.0f} s) : {len(APP)} / {len(VAL)} / {len(TST)} images", flush=True)


class PostTraitement(nn.Module):
    def __init__(self, c=48, n=6):
        super().__init__()
        couches = [nn.Conv2d(3, c, 3, padding=1)]
        for _ in range(n - 2):
            couches += [nn.LeakyReLU(0.1), nn.Conv2d(c, c, 3, padding=1)]
        couches += [nn.LeakyReLU(0.1), nn.Conv2d(c, 3, 3, padding=1)]
        self.f = nn.Sequential(*couches)
        nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)   # depart : identite

    def forward(self, x):
        return x + self.f(x)


post = PostTraitement()
g_s = net.g_s


def ssim_unif(x, y):
    f = lambda t: F.avg_pool2d(t, 7, stride=1)
    ux, uy = f(x), f(y); cn = 49.0 / 48.0
    vx = cn * (f(x * x) - ux * ux); vy = cn * (f(y * y) - uy * uy); vxy = cn * (f(x * y) - ux * uy)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))).mean(dim=(1, 2, 3))


def decoder(y, avec_post=True):
    xh = g_s(y)
    return post(xh) if avec_post else xh


@torch.no_grad()
def mesurer(Y, X, avec_post=True):
    g_s.eval(); post.eval()
    P, S = [], []
    for i in range(0, len(X), 128):
        xh = decoder(Y[i:i + 128], avec_post).clamp(0, 1)
        x = X[i:i + 128]
        P.append(-10 * torch.log10(((xh - x) ** 2).mean(dim=(1, 2, 3)))); S.append(ssim_unif(xh.double(), x.double()))
    g_s.train(); post.train()
    p, s = torch.cat(P).mean().item(), torch.cat(S).mean().item()
    return p * s, p, s


ref_v, ref_t = mesurer(Y_VAL, VAL, False), mesurer(Y_TST, TST, False)
print(f"decodeur livre : validation PxS {ref_v[0]:.3f} | test PxS {ref_t[0]:.3f} ({ref_t[1]:.3f} dB, SSIM {ref_t[2]:.4f})", flush=True)
opt = torch.optim.Adam([{"params": g_s.parameters(), "lr": 1e-5}, {"params": post.parameters(), "lr": 5e-4}])
meilleur, LOT = ref_v[0], 16
for e in range(E):
    f_lr = 0.5 * (1 + math.cos(math.pi * e / E))
    opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = 1e-5 * f_lr, 5e-4 * f_lr
    perm, t0, tot, n = torch.randperm(len(APP)), time.time(), 0.0, 0
    for i in range(0, len(perm) - LOT + 1, LOT):
        j = perm[i:i + LOT]
        x, y = APP[j], Y_APP[j]
        xh = decoder(y)
        mse = ((xh - x) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
        pxs = (-10 * torch.log10(mse) * ssim_unif(xh.clamp(0, 1), x)).mean()
        opt.zero_grad(); (-pxs).backward(); opt.step()
        tot += pxs.item(); n += 1
    v = mesurer(Y_VAL, VAL)
    garde = v[0] > meilleur
    if garde:
        meilleur = v[0]
        torch.save({"g_s": g_s.state_dict(), "post": post.state_dict()}, SORTIE)
    print(f"epoque {e + 1:2d} ({time.time() - t0:.0f} s) | appr. PxS {tot / n:.3f} | validation PxS {v[0]:.3f} "
          f"({v[1]:.3f} dB, SSIM {v[2]:.4f}){' <- garde' if garde else ''}", flush=True)
d = torch.load(SORTIE)
g_s.load_state_dict(d["g_s"]); post.load_state_dict(d["post"])
t = mesurer(Y_TST, TST)
print(f"TEST (1 248 images) : decodeur livre PxS {ref_t[0]:.3f} -> decodeur sol renforce PxS {t[0]:.3f} "
      f"({t[1]:.3f} dB, SSIM {t[2]:.4f}) ; taux inchange (codeur et modele d'entropie figes)")
