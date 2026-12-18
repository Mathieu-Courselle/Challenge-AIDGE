"""Etude des canaux latents actifs, par les DONNEES (bmshj2018-factorized, qualite au choix).

En qualite 3, les canaux morts se voyaient dans les poids (somme |w| < 0,1 : 139 canaux).
En qualite 8, aucun canal n'a de poids quasi nuls (somme |w| >= 0,81) : un canal est dit mort quand
son symbole round(y - mediane) vaut 0 sur TOUTES les images d'apprentissage (DataSet/train).
Le choix est fait sur train et verifie sur test (jamais vu). Marge : max |y - mediane| sur les canaux
morts (un symbole change a 0,5).

Usage (Ubuntu) :
  . ~/aidge_project/venv_compressai/bin/activate
  python3 etude_canaux_actifs.py [--ckpt affine_q8.pth.tar]   [--nom q8n128]  -> canaux_morts_compressai_<nom>.json
"""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import glob
import json
import sys

import numpy as np
import torch
from PIL import Image
from compressai.zoo import bmshj2018_factorized

torch.set_grad_enabled(False)
import modele_q8   # poids d'origine, ou modele affine : --ckpt affine_q8.pth.tar
CKPT = modele_q8.ckpt_demande()
Q = 8
DATA = DATASET
SORTIE = f"canaux_morts_compressai_{modele_q8.nom_demande()}.json"   # --nom q8 (defaut) ou q8n128
net = modele_q8.charger(CKPT)
med = net.entropy_bottleneck._get_medians().reshape(-1).numpy()
M = med.size


def latents(dossier):
    files = sorted(glob.glob(f"{DATA}/{dossier}/*.png"))
    ys = []
    for i in range(0, len(files), 256):
        x = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
                                       for f in files[i:i + 256]]).transpose(0, 3, 1, 2).copy())
        ys.append(net.g_a(x).numpy())
    y = np.concatenate(ys) - med[None, :, None, None]            # N, M, 4, 4 (centre sur la mediane)
    return len(files), y


n_tr, y_tr = latents("train")
n_te, y_te = latents("test")
nz_tr = (np.round(y_tr) != 0).sum(axis=(0, 2, 3))
nz_te = (np.round(y_te) != 0).sum(axis=(0, 2, 3))
MARGE = 0.25                                              # mort : |y - mediane| < 0,25 partout (seuil 0,5)
max_tr = np.abs(y_tr).max(axis=(0, 2, 3))
morts = np.where((nz_tr == 0) & (max_tr < MARGE))[0]
actifs = np.setdiff1d(np.arange(M), morts)
marge_tr = np.abs(y_tr[:, morts]).max() if morts.size else 0.0
marge_te = np.abs(y_te[:, morts]).max() if morts.size else 0.0
w = net.g_a[6].weight.numpy()
l1 = np.abs(w).reshape(w.shape[0], -1).sum(1)
print(f"qualite {Q} : {M} canaux latents | images train {n_tr}, test {n_te}")
print(f"canaux actifs (au moins un symbole non nul sur train) : {actifs.size} | morts : {morts.size}")
print(f"symboles non nuls des canaux morts sur test : {int(nz_te[morts].sum())} "
      f"(canaux concernes : {morts[nz_te[morts] > 0].tolist()})")
print(f"max |y - mediane| sur les canaux morts : train {marge_tr:.4f}, test {marge_te:.4f} (seuil 0,5)")
print(f"canaux actifs les plus rares sur train (symboles non nuls) : "
      f"{sorted(nz_tr[actifs].tolist())[:10]} sur {n_tr * 16} positions")
print(f"somme |w| de conv6 : morts {l1[morts].min():.3f}..{l1[morts].max():.3f} | "
      f"actifs {l1[actifs].min():.3f}..{l1[actifs].max():.3f}")
json.dump({"qualite": Q, "critere": "symbole nul sur toutes les images de DataSet/train",
           "dead": morts.tolist(), "alive": actifs.tolist(), "medians": med.tolist(),
           "marge_train": float(marge_tr), "marge_test": float(marge_te),
           "symboles_non_nuls_morts_test": int(nz_te[morts].sum()),
           "nonzero_train": nz_tr.tolist(), "nonzero_test": nz_te.tolist()},
          open(SORTIE, "w"), indent=1)
print("ecrit :", SORTIE)
