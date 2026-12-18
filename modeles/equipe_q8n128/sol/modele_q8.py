"""Modele bmshj2018-factorized qualite 8 : poids CompressAI d'origine, ou modele affine sur le dataset
(affine_q8.pth.tar, produit par affiner_q8.py). Utilise par tous les scripts de ce dossier.
Choix du modele : option --ckpt FICHIER sur la ligne de commande, sinon variable d'environnement
BALLE_Q8_CKPT, sinon poids d'origine."""
import os
import sys

import torch
from compressai.zoo import bmshj2018_factorized

ICI = os.path.dirname(os.path.abspath(__file__))


def ckpt_demande():
    if "--ckpt" in sys.argv:
        i = sys.argv.index("--ckpt")
        f = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return f
    return os.environ.get("BALLE_Q8_CKPT") or None


def nom_demande():
    """--nom NOM : suffixe des fichiers produits (q8 par defaut ; q8n128 pour le codeur elague)."""
    if "--nom" in sys.argv:
        i = sys.argv.index("--nom")
        n = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return n
    return "q8"


class PostTraitement(torch.nn.Module):
    """Post-traitement residuel du decodeur au sol (decodeur_sol.py) : x' = x + f(x)."""

    def __init__(self, c=48, n=6):
        super().__init__()
        nn = torch.nn
        couches = [nn.Conv2d(3, c, 3, padding=1)]
        for _ in range(n - 2):
            couches += [nn.LeakyReLU(0.1), nn.Conv2d(c, c, 3, padding=1)]
        couches += [nn.LeakyReLU(0.1), nn.Conv2d(c, 3, 3, padding=1)]
        self.f = nn.Sequential(*couches)

    def forward(self, x):
        return x + self.f(x)


def decodeur_sol(net, fichier):
    """Remplace g_s par le decodeur au sol renforce (g_s affine + post-traitement)."""
    d = torch.load(fichier, map_location="cpu")
    net.g_s.load_state_dict(d["g_s"])
    post = PostTraitement()
    post.load_state_dict(d["post"])
    net.g_s = torch.nn.Sequential(net.g_s, post).eval()
    return net


def codeur_n(n, m=320):
    """g_a de bmshj2018-factorized avec n canaux caches (le decodeur g_s garde N = 192)."""
    from compressai.layers import GDN
    from compressai.models.utils import conv
    return torch.nn.Sequential(conv(3, n), GDN(n), conv(n, n), GDN(n), conv(n, n), GDN(n), conv(n, m))


def charger(ckpt=None):
    """Modele q8 ; si le fichier vient de elaguer_q8_128.py / affiner_q8.py --n128, codeur a 128 canaux."""
    net = bmshj2018_factorized(quality=8, pretrained=True)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu")
        n = sd["g_a.0.weight"].shape[0]
        if n != net.g_a[0].weight.shape[0]:
            net.g_a = codeur_n(n)
        eb = net.entropy_bottleneck          # tables du codeur entropique : taille du fichier
        for b in ("_quantized_cdf", "_offset", "_cdf_length"):
            if "entropy_bottleneck." + b in sd:
                eb.register_buffer(b, torch.zeros_like(sd["entropy_bottleneck." + b]))
        torch.nn.Module.load_state_dict(net, sd)
    net.update(force=True)
    return net.eval()
