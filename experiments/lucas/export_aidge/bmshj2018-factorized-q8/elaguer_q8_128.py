"""Elagage du codeur g_a q8 de 192 a 128 canaux caches (decodeur g_s inchange, N = 192).

Pour chaque couche cachee k (sortie de conv0/conv2/conv4, GDN k, entree de la convolution suivante),
score du canal c = moyenne de |sortie du GDN| sur 1 000 images d'apprentissage x somme des |poids| de la
convolution suivante qui lisent ce canal. On garde les 128 meilleurs : lignes de la convolution
d'avant, colonnes de la suivante, sous-matrice gamma[garde][garde] et beta[garde] du GDN.
Le modele obtenu (128 canaux, ~155 MMAC comme la q3) est ensuite affine : affiner_q8.py --n128.

Usage (Ubuntu) : python3 elaguer_q8_128.py [modele_de_depart.pth.tar] -> init_q8n128.pth.tar
"""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import glob
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import modele_q8

torch.set_grad_enabled(False)
SRC = sys.argv[1] if len(sys.argv) > 1 else None
N2 = 128
net = modele_q8.charger(SRC)
ga = net.g_a
DATA = DATASET
train = sorted(glob.glob(f"{DATA}/train/*.png"))
cal = torch.from_numpy(np.stack([np.asarray(Image.open(train[i]).convert("RGB"), np.float32) / 255.0
                                 for i in np.random.default_rng(0).choice(len(train), 1000, replace=False)])
                       .transpose(0, 3, 1, 2).copy())

garde, h = [], cal
for k in range(3):
    h = ga[2 * k + 1](ga[2 * k](h))                       # conv puis GDN
    act = h.abs().mean(dim=(0, 2, 3))
    wsuiv = ga[2 * k + 2].weight.abs().sum(dim=(0, 2, 3))
    score = act * wsuiv
    g = torch.sort(torch.argsort(score, descending=True)[:N2]).values
    garde.append(g)
    print(f"couche {k + 1} : score garde {score[g].sum() / score.sum() * 100:.1f} % du total ; "
          f"plus petit score garde / plus grand ecarte : {score[g].min():.4f} / "
          f"{score[torch.tensor([i for i in range(score.numel()) if i not in set(g.tolist())])].max():.4f}")

nouveau = modele_q8.codeur_n(N2)
for k in range(4):
    c_old, c_new = ga[2 * k], nouveau[2 * k]
    w = c_old.weight
    if k < 3:
        w = w[garde[k]]
    if k > 0:
        w = w[:, garde[k - 1]]
    c_new.weight.copy_(w)
    c_new.bias.copy_(c_old.bias[garde[k]] if k < 3 else c_old.bias)
for k in range(3):
    g_old, g_new, idx = ga[2 * k + 1], nouveau[2 * k + 1], garde[k]
    g_new.gamma.copy_(g_old.gamma[idx][:, idx])            # parametres bruts (reparametrisation par element)
    g_new.beta.copy_(g_old.beta[idx])

y_ref = ga(cal[:200])
net.g_a = nouveau
y_new = net.g_a(cal[:200])
print(f"latents : ecart moyen |y_128 - y_192| = {(y_new - y_ref).abs().mean():.4f} "
      f"(|y| moyen {y_ref.abs().mean():.4f})")
torch.save(net.state_dict(), "init_q8n128.pth.tar")
print("ecrit : init_q8n128.pth.tar")
