"""Affinage de bmshj2018-factorized (qualite 8 par defaut) sur DataSet/train, pour les metriques du
concours, puis entrainement avec simulation de l'int8 (QAT) du programme LoCod.

Perte : L = bpp - MU * PxS, PxS = moyenne sur le lot de PSNR(image) x SSIM(image) (SSIM a fenetre
uniforme 7x7, comme skimage). MU = 0,47 bpp par point de PxS : c'est la pente debit / qualite du
modele d'origine (lambda = 0,18 en MSE), donc le debit reste a peu pres celui d'origine et le gain
va a la qualite. Le decodeur g_s et le modele d'entropie sont affines aussi (ils servent au sol).

Phase 1 (flottant) puis phase 2 (QAT) : dans g_a, meme calcul que la carte :
  conv0 avec poids int16 par canal ; activations int8 apres chaque GDN avec une echelle par canal
  (centile 99,99 sur 1 000 images de calibration, recalculee a chaque epoque) ; poids de conv2/4/6
  int8 par canal de sortie apres compensation de l'echelle d'activation ; gamma <= 1e-6 mis a zero.
  Arrondis par estimateur << droit >> (gradient identite).
Le meilleur modele est choisi sur une validation (600 images d'apprentissage mises de cote), avec le
chemin int8 simule ; DataSet/test n'est jamais utilise ici.

Usage (Ubuntu) : . ~/aidge_project/venv_compressai/bin/activate
                 python3 affiner_q8.py [epoques_flottant] [epoques_qat]      (defaut 8 et 8)
Sortie : affine_q8.pth.tar (state_dict CompressAI complet, modele d'entropie mis a jour) + journal.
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
import torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_factorized

import modele_q8

torch.manual_seed(0)
Q = 8
MU = 0.40                         # ajuste a chaque epoque pour garder le debit d'origine
ARGS = sys.argv[1:]
# --n128 INIT PROF : codeur elague a 128 canaux (elaguer_q8_128.py -> INIT), distille depuis le codeur
# complet PROF (ses latents servent de cible au debut de la phase flottante), meme debit cible que le
# q8 d'origine. Fichiers : affine_q8n128.pth.tar (+ _qualite).
N128 = None
if "--n128" in ARGS:
    i = ARGS.index("--n128"); N128 = (ARGS[i + 1], ARGS[i + 2]); del ARGS[i:i + 3]
SEUIL_G = 1e-6                    # --seuil-gamma X : gamma <= X mis a zero (doit egaler celui de l'export)
if "--seuil-gamma" in ARGS:
    i = ARGS.index("--seuil-gamma"); SEUIL_G = float(ARGS[i + 1]); del ARGS[i:i + 2]
SORTIE_FORCEE = None              # --sortie FICHIER
if "--sortie" in ARGS:
    i = ARGS.index("--sortie"); SORTIE_FORCEE = ARGS[i + 1]; del ARGS[i:i + 2]
NB_FILS = 12
if "--fils" in ARGS:
    i = ARGS.index("--fils"); NB_FILS = int(ARGS[i + 1]); del ARGS[i:i + 2]
torch.set_num_threads(NB_FILS)
E1 = int(ARGS[0]) if len(ARGS) > 0 else 8
E2 = int(ARGS[1]) if len(ARGS) > 1 else 8
LOT = 16
SORTIE = SORTIE_FORCEE or ("affine_q8n128.pth.tar" if N128 else "affine_q8.pth.tar")
LR1 = 5e-5 if N128 else 2e-5      # le codeur elague a plus a reapprendre
DISTIL = 2.0 if N128 else 0.0     # poids initial de la distillation des latents (decroit jusqu'a 0)
DATA = DATASET


def charger(files):
    return torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), np.uint8)
                                      for f in files]).transpose(0, 3, 1, 2).copy())


train = sorted(glob.glob(f"{DATA}/train/*.png"))
rng = np.random.default_rng(1)
idx_val = rng.choice(len(train), 600, replace=False)
idx_app = np.setdiff1d(np.arange(len(train)), idx_val)
APP = charger([train[i] for i in idx_app])                     # uint8, N x 3 x 64 x 64
VAL = charger([train[i] for i in idx_val]).float() / 255.0
CAL = APP[np.random.default_rng(0).choice(len(APP), 1000, replace=False)].float() / 255.0
print(f"apprentissage {len(APP)} images, validation {len(VAL)}, calibration {len(CAL)}", flush=True)

if N128:
    net = modele_q8.charger(N128[0]).train()
    prof = modele_q8.charger(N128[1]).g_a.eval()
    for p_ in prof.parameters():
        p_.requires_grad_(False)
else:
    net = bmshj2018_factorized(quality=Q, pretrained=True)
    prof = None
ga = net.g_a


def ssim_unif(x, y):
    f = lambda t: F.avg_pool2d(t, 7, stride=1)
    ux, uy = f(x), f(y); cn = 49.0 / 48.0
    vx = cn * (f(x * x) - ux * ux); vy = cn * (f(y * y) - uy * uy); vxy = cn * (f(x * y) - ux * uy)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))).mean(dim=(1, 2, 3))


def ste_round(x):
    return x + (torch.round(x) - x).detach()


def gdn(h, m):
    g = m.gamma_reparam(m.gamma)
    g = g * (g > SEUIL_G).float().detach()                    # gamma <= seuil mis a zero (export)
    b = m.beta_reparam(m.beta)
    return h / torch.sqrt(F.conv2d(h * h, g[:, :, None, None], b))


S_ACT = None                                                    # [3][N] echelles d'activation


@torch.no_grad()
def calibrer():
    global S_ACT
    s, h = [], F.conv2d(CAL, ga[0].weight, ga[0].bias, stride=2, padding=2)
    for k in range(3):
        h = gdn(h, ga[2 * k + 1])
        a = h.abs().permute(1, 0, 2, 3).reshape(h.shape[1], -1).numpy()
        s.append(torch.from_numpy(np.maximum(np.percentile(a, 99.99, axis=1) / 127.0, 1e-8).astype(np.float32)))
        if k < 2:
            h = F.conv2d(h, ga[2 * k + 2].weight, ga[2 * k + 2].bias, stride=2, padding=2)
    S_ACT = s


def ga_int8(x):
    """g_a avec le calcul de la carte simule (gradients par estimateur droit)."""
    c0 = ga[0]
    s0 = c0.weight.detach().abs().reshape(c0.weight.shape[0], -1).max(1)[0] / 32767.0
    w0 = ste_round(c0.weight / s0[:, None, None, None]) * s0[:, None, None, None]
    px = ste_round(x * 255.0) / 255.0
    h = F.conv2d(px, w0, c0.bias, stride=2, padding=2)
    for k in range(3):
        h = gdn(h, ga[2 * k + 1])
        sa = S_ACT[k][None, :, None, None]
        a = torch.clamp(ste_round(h / sa), -127, 127) * sa
        c = ga[2 * k + 2]
        w2 = c.weight * S_ACT[k][None, :, None, None]
        sw = w2.detach().abs().reshape(w2.shape[0], -1).max(1)[0] / 127.0
        wq = torch.clamp(ste_round(w2 / sw[:, None, None, None]), -127, 127) * sw[:, None, None, None]
        h = F.conv2d(a, wq / S_ACT[k][None, :, None, None], c.bias, stride=2, padding=2)
    return h


def passe(x, qat, avec_y=False):
    y = ga_int8(x) if qat else ga(x)
    y_hat, lik = net.entropy_bottleneck(y)
    xh = net.g_s(y_hat)
    return (xh, lik, y) if avec_y else (xh, lik)


@torch.no_grad()
def valider(qat):
    net.eval()
    P, S, R = [], [], []
    for i in range(0, len(VAL), 100):
        x = VAL[i:i + 100]
        xh, lik = passe(x, qat)
        xh = xh.clamp(0, 1)
        P.append(-10 * torch.log10(((xh - x) ** 2).mean(dim=(1, 2, 3)))); S.append(ssim_unif(xh.double(), x.double()))
        R.append(-torch.log2(lik).sum(dim=(1, 2, 3)) / 4096)
    net.train()
    p, s = torch.cat(P).mean().item(), torch.cat(S).mean().item()
    return p * s, p, s, torch.cat(R).mean().item()


params = [p for n, p in net.named_parameters() if not n.endswith(".quantiles")]
aux = [p for n, p in net.named_parameters() if n.endswith(".quantiles")]
opt_aux = torch.optim.Adam(aux, 1e-3)


def epoque(opt, qat, lr, w_distil=0.0):
    for g in opt.param_groups:
        g["lr"] = lr
    perm = torch.randperm(len(APP))
    t0, tot, n = time.time(), np.zeros(3), 0
    for i in range(0, len(perm) - LOT + 1, LOT):
        x = APP[perm[i:i + LOT]].float() / 255.0
        if torch.rand(1) < 0.5:
            x = x.flip(3)
        x = torch.rot90(x, int(torch.randint(4, (1,))), (2, 3))
        xh, lik, y = passe(x, qat, True)
        bpp = -torch.log2(lik).sum() / (x.shape[0] * 4096)
        mse = ((xh - x) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
        pxs = (-10 * torch.log10(mse) * ssim_unif(xh.clamp(0, 1), x)).mean()
        loss = bpp - MU * pxs
        if w_distil > 0:                           # distillation : latents du codeur complet
            with torch.no_grad():
                y_prof = prof(x)
            loss = loss + w_distil * ((y - y_prof) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        la = net.aux_loss(); opt_aux.zero_grad(); la.backward(); opt_aux.step()
        tot += [bpp.item(), pxs.item(), loss.item()]; n += 1
    return tot / n, time.time() - t0


calibrer()
ref_f, ref_q = valider(False), valider(True)
print(f"origine : validation flottant PxS {ref_f[0]:.3f} ({ref_f[1]:.3f} dB, SSIM {ref_f[2]:.4f}, {ref_f[3]:.4f} bpp)"
      f" | int8 PxS {ref_q[0]:.3f} ({ref_q[3]:.4f} bpp)", flush=True)
meilleur = meilleur_libre = ref_q[0]
CIBLE = ref_q[3]                      # debit int8 du modele d'origine en validation : a ne pas depasser
if N128:
    CIBLE = 2.1009                    # debit int8 du q8 d'origine (192 canaux) sur cette validation
else:
    torch.save(net.state_dict(), "origine_q8.pth.tar")
opt = torch.optim.Adam(params, LR1)
plan = [(False, LR1 * 0.5 * (1 + math.cos(math.pi * e / E1))) for e in range(E1)] + \
       [(True, 1e-5 * 0.5 * (1 + math.cos(math.pi * e / E2))) for e in range(E2)]
for e, (qat, lr) in enumerate(plan):
    if qat:
        calibrer()
    (bpp, pxs, loss), dt = epoque(opt, qat, lr, 0.0 if qat else DISTIL * max(0.0, 1 - e / (0.75 * E1)))
    if qat:
        calibrer()
    vf, vq = valider(False), valider(True)
    garde = vq[0] > meilleur and vq[3] <= CIBLE + 0.005
    if garde:
        meilleur = vq[0]
        net.update(force=True)
        torch.save(net.state_dict(), SORTIE)
    if vq[0] > meilleur_libre:                     # variante << qualite max >> (debit libre)
        meilleur_libre = vq[0]
        net.update(force=True)
        torch.save(net.state_dict(), SORTIE.replace(".pth", "_qualite.pth"))
    MU_AVANT = MU
    MU = MU * (CIBLE / vq[3]) ** 6                 # debit trop haut -> qualite moins payee
    print(f"epoque {e + 1:2d} {'QAT ' if qat else 'flot'} lr {lr:.1e} MU {MU_AVANT:.3f} ({dt:.0f} s) | appr. {bpp:.3f} bpp PxS {pxs:.2f} | "
          f"val. flottant PxS {vf[0]:.3f} ({vf[3]:.4f} bpp) | val. int8 PxS {vq[0]:.3f} "
          f"({vq[1]:.3f} dB, SSIM {vq[2]:.4f}, {vq[3]:.4f} bpp){' <- garde' if garde else ''}", flush=True)
print(f"meilleur int8 en validation a debit constant : {meilleur:.3f} (origine {ref_q[0]:.3f}) -> {SORTIE}")
print(f"meilleur int8 en validation, debit libre : {meilleur_libre:.3f} -> {SORTIE.replace('.pth', '_qualite.pth')}")
