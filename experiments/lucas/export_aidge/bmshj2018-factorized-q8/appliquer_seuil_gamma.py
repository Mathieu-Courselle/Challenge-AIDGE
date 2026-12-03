"""Applique definitivement un seuil aux gamma du GDN du codeur (gamma <= seuil -> 0) dans un fichier de
modele, pour que tous les outils (ONNX, etude des canaux, Aidge, generateur, sol) voient le meme reseau
que celui entraine avec affiner_q8.py --seuil-gamma.
Usage : python3 appliquer_seuil_gamma.py entree.pth.tar seuil sortie.pth.tar"""
import sys

import torch

import modele_q8

src, seuil, dst = sys.argv[1], float(sys.argv[2]), sys.argv[3]
net = modele_q8.charger(src)
with torch.no_grad():
    for k in (1, 3, 5):
        g = net.g_a[k]
        gam = g.gamma_reparam(g.gamma)
        borne = g.gamma_reparam.lower_bound.bound if hasattr(g.gamma_reparam.lower_bound, "bound") else None
        masque = gam <= seuil
        # parametre brut minimal : la reparametrisation donne alors (presque) 0, < 1e-6
        g.gamma.data[masque] = torch.sqrt(g.gamma_reparam.pedestal) if borne is None else borne
        apres = g.gamma_reparam(g.gamma)
        print(f"GDN {k // 2 + 1} : {int((apres > 1e-6).sum())} / {apres.numel()} gamma non nuls, "
              f"max des gamma mis a zero {apres[masque].max().item():.2e}")
net.update(force=True)
torch.save(net.state_dict(), dst)
print("ecrit :", dst)
