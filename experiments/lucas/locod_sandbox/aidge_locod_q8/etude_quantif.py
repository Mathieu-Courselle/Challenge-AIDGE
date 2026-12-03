"""Etude de la quantification int8 (qualite au choix, 8 par defaut) : d'ou vient la perte, et peut-on
la reduire sans rien changer au calcul sur la carte ?

Variantes (meme schema que gen_ga_locod.py : conv0 en entiers, activations int8 avec une echelle
par canal compensee dans les poids, poids int8 par canal de sortie) :
  - sensibilite : une seule des trois convolutions en int8 (les autres en flottant) ;
  - centile de calibration des activations : 99,9 / 99,99 / 99,999 / 100 (max) ;
  - correction de biais (empirique) : pour chaque convolution int8, on retire du biais l'erreur
    moyenne, canal par canal, entre la sortie int8 et la sortie flottante du reseau d'origine,
    mesuree sur les images de calibration (couche apres couche). Rien ne change sur la carte : le
    biais est deja ajoute en flottant apres l'accumulation entiere (z = acc * s_w + biais).
Le choix se fait sur une VALIDATION (1 000 images d'apprentissage, distinctes de la calibration) ;
le resultat final est donne sur DataSet/test (1 248 images).

Usage (Ubuntu) : . ~/aidge_project/venv_compressai/bin/activate && python3 etude_quantif.py [--ckpt affine_q8.pth.tar]
"""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import glob
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_factorized

torch.set_grad_enabled(False)
sys.path.insert(0, os.path.join(RACINE, "export_aidge/bmshj2018-factorized-q8"))
import modele_q8   # noqa: E402  (--ckpt affine_q8.pth.tar : modele affine, sinon origine)
CKPT = modele_q8.ckpt_demande()
Q = 8

EXPORT = os.path.join(RACINE, "export_aidge/bmshj2018-factorized-q8/export_ga_acetone_optim_q8")
DATA = DATASET


def lire_param(nom):
    txt = open(os.path.join(EXPORT, "dnn", "include", "parameters", nom + ".h"), encoding="utf8").read()
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    corps = txt[txt.index("{") + 1: txt.rindex("}")]
    return np.array([float.fromhex(v) for v in re.findall(r"-?0x[0-9a-fA-F.]+p[+-]?\d+", corps)], np.float32)


info = json.load(open(os.path.join(EXPORT, "canaux_latents.json")))
actifs = info["canaux_actifs"]
B = [lire_param(f"data_{k}_bias") for k in (0, 2, 4, 6)]
N = B[0].size
W = [lire_param(f"data_{k}_weight").reshape(-1, 3 if k == 0 else N, 5, 5) for k in (0, 2, 4, 6)]
G = [torch.from_numpy(lire_param(f"data_{k}_gamma").reshape(N, N)) for k in (1, 3, 5)]
BETA = [torch.from_numpy(lire_param(f"data_{k}_beta")) for k in (1, 3, 5)]
Wt = [torch.from_numpy(w) for w in W]; Bt = [torch.from_numpy(b) for b in B]


def gdn(h, k):
    return h / torch.sqrt(F.conv2d(h * h, G[k][:, :, None, None], BETA[k]))


def charger(files):
    return torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
                                      for f in files]).transpose(0, 3, 1, 2).copy())


train = sorted(glob.glob(f"{DATA}/train/*.png"))
test = sorted(glob.glob(f"{DATA}/test/*.png"))
rng = np.random.default_rng(0)
perm = rng.choice(len(train), 1000, replace=False)                # = calibration de gen_ga_locod.py
cal = charger([train[i] for i in perm])
reste = np.setdiff1d(np.arange(len(train)), perm)
val = charger([train[i] for i in np.random.default_rng(1).choice(reste, 1000, replace=False)])
tst = charger(test)

# activations flottantes de calibration (entrees des convolutions 2/4/6, sorties flottantes de reference)
h = F.conv2d(cal, Wt[0], Bt[0], stride=2, padding=2)
ACT_ABS, Z_REF = [], []
for k in range(3):
    h = gdn(h, k)
    ACT_ABS.append(h.abs().permute(1, 0, 2, 3).reshape(N, -1).numpy())
    h = F.conv2d(h, Wt[k + 1], Bt[k + 1], stride=2, padding=2)
    Z_REF.append(h)
s0w = (np.abs(W[0]).reshape(N, -1).max(1) / 32767.0).astype(np.float32)
W0Q = torch.from_numpy(np.clip(np.round(W[0] / s0w[:, None, None, None]), -32767, 32767).astype(np.float64))
S0C = torch.from_numpy((s0w / np.float32(255.0)).astype(np.float32))


def conv0_entier(x):
    acc = F.conv2d(torch.round(x.double() * 255.0), W0Q, stride=2, padding=2).float()
    return acc * S0C[None, :, None, None] + Bt[0][None, :, None, None]


class Codeur:
    def __init__(self, centile=99.99, couches=(0, 1, 2), corr_biais=False):
        self.couches = couches
        self.s_act = [np.maximum(np.percentile(a, centile, axis=1) / 127.0, 1e-8).astype(np.float32) for a in ACT_ABS]
        self.wq, self.sw, self.b = [], [], [b.clone() for b in Bt[1:]]
        for k, w in enumerate(W[1:]):
            w2 = (w * self.s_act[k][None, :, None, None]).astype(np.float32)
            s_w = (np.abs(w2).reshape(w2.shape[0], -1).max(1) / 127.0).astype(np.float32)
            self.wq.append(torch.from_numpy(np.clip(np.round(w2 / s_w[:, None, None, None]), -127, 127).astype(np.float64)))
            self.sw.append(torch.from_numpy(s_w))
        self.corr = [np.zeros(b.numel(), np.float32) for b in Bt[1:]]
        if corr_biais:                     # couche apres couche, sur les images de calibration
            for k in range(3):
                z = self.sortie(cal, jusqua=k)
                d = (z - Z_REF[k]).mean(dim=(0, 2, 3))
                self.b[k] = self.b[k] - d
                self.corr[k] = d.numpy()

    def conv(self, h, k):
        if k not in self.couches:
            return F.conv2d(h, Wt[k + 1], Bt[k + 1], stride=2, padding=2) + (self.b[k] - Bt[k + 1])[None, :, None, None]
        inv = torch.from_numpy((np.float32(1) / self.s_act[k]).astype(np.float32))
        a = torch.clamp(torch.round(h * inv[None, :, None, None]), -127, 127)
        acc = F.conv2d(a.double(), self.wq[k], stride=2, padding=2).float()
        return acc * self.sw[k][None, :, None, None] + self.b[k][None, :, None, None]

    def sortie(self, x, jusqua=2):
        h = conv0_entier(x)
        for k in range(jusqua + 1):
            h = self.conv(gdn(h, k), k)
        return h


net = modele_q8.charger(CKPT)
med = net.entropy_bottleneck._get_medians().reshape(-1)


def ssim_unif(x, y):
    x, y = x.double(), y.double()
    f = lambda t: F.avg_pool2d(t, 7, stride=1)
    ux, uy = f(x), f(y)
    cn = 49.0 / 48.0
    vx = cn * (f(x * x) - ux * ux); vy = cn * (f(y * y) - uy * uy); vxy = cn * (f(x * y) - ux * uy)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))).mean(dim=(1, 2, 3)).float()


def evaluer(enc, x):
    ps, ss, bp = [], [], []
    for i in range(0, len(x), 128):
        xb = x[i:i + 128]
        y = med.reshape(1, -1, 1, 1).repeat(len(xb), 1, 4, 4).clone()
        y[:, actifs] = enc(xb)[:, :len(actifs)] if enc is not None else net.g_a(xb)[:, actifs]
        y_hat, lik = net.entropy_bottleneck(y)
        xh = net.g_s(y_hat).clamp(0, 1)
        ps.append(-10 * torch.log10(((xh - xb) ** 2).mean(dim=(1, 2, 3))))
        ss.append(ssim_unif(xh, xb))
        bp.append(-torch.log2(lik).sum(dim=(1, 2, 3)) / 4096)
    p, s, b = torch.cat(ps).mean().item(), torch.cat(ss).mean().item(), torch.cat(bp).mean().item()
    return p * s, p, s, b


def ligne(nom, r, ref=None):
    d = f" | perte {r[0] - ref[0]:+.3f}" if ref else ""
    return f"  {nom:44s} PxS {r[0]:.3f} | PSNR {r[1]:.3f} | SSIM {r[2]:.4f} | {r[3]:.4f} bpp{d}"


print(f"qualite {Q}, N = {N}, {len(actifs)} latents actifs ; validation : 1 000 images d'apprentissage")
ref_v = evaluer(None, val)
print(ligne("flottant (CompressAI)", ref_v))
variantes = {
    "int8 conv2 seule": dict(couches=(0,)),
    "int8 conv4 seule": dict(couches=(1,)),
    "int8 conv6 seule": dict(couches=(2,)),
    "int8 complet, centile 99,9": dict(centile=99.9),
    "int8 complet, centile 99,99 (actuel)": dict(centile=99.99),
    "int8 complet, centile 99,999": dict(centile=99.999),
    "int8 complet, max (centile 100)": dict(centile=100.0),
    "int8, centile 99,99 + correction de biais": dict(centile=99.99, corr_biais=True),
    "int8, centile 99,999 + correction de biais": dict(centile=99.999, corr_biais=True),
}
res = {}
for nom, kw in variantes.items():
    c = Codeur(**kw)
    res[nom] = (c, evaluer(c.sortie, val))
    print(ligne(nom, res[nom][1], ref_v), flush=True)
meilleur = max((n for n in res if n.startswith("int8 complet") or "correction" in n), key=lambda n: res[n][1][0])
print(f"meilleure variante sur la validation : {meilleur}")
print(f"--- test ({len(tst)} images)")
ref_t = evaluer(None, tst)
print(ligne("flottant (CompressAI)", ref_t))
for nom in ("int8 complet, centile 99,99 (actuel)", meilleur):
    print(ligne(nom, evaluer(res[nom][0].sortie, tst), ref_t))
c = res[meilleur][0]
print("corrections de biais (|moyenne| / max par couche) :",
      [f"{np.abs(d).mean():.4f}/{np.abs(d).max():.4f}" for d in c.corr])
