"""Etude : mise a zero des petits coefficients gamma du GDN (bmshj2018-factorized, qualite 3).
Compte les symboles round(y - mediane) qui changent sur DataSet/test selon le seuil.
Resultat (06/11/2026, 1 248 images) : seuil 1e-6 -> 30,7 % des gamma gardes, 1 symbole different
sur 3 833 856 (bruit d'arrondi). Seuil retenu dans optim_export_acetone.py : 1e-6.
Usage (Ubuntu) : . ~/aidge_project/venv_compressai/bin/activate && python3 etude_gamma.py ~/aidge_project/DataSet/test
"""
import glob, sys, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_factorized
torch.set_grad_enabled(False)
net = bmshj2018_factorized(quality=3, pretrained=True).eval()
ga = net.g_a
med = net.entropy_bottleneck._get_medians().reshape(1, -1, 1, 1)
files = sorted(glob.glob(sys.argv[1] + "/*.png"))
X = torch.stack([torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255.).permute(2, 0, 1) for f in files])
G = [(g.gamma_reparam(g.gamma).clone(), g.beta_reparam(g.beta).clone()) for g in (ga[1], ga[3], ga[5])]
def run(th, rel=False):
    h = X
    nz = tot = 0
    for k in range(3):
        h = F.conv2d(h, ga[2*k].weight, ga[2*k].bias, stride=2, padding=2)
        g, b = G[k]
        g2 = g.clone()
        if rel:   # seuil relatif a la plus grande valeur de la ligne
            g2[g2 < th * g2.amax(1, keepdim=True)] = 0
        else:
            g2[g2 < th] = 0
        nz += int((g2 != 0).sum()); tot += g2.numel()
        h = h / torch.sqrt(F.conv2d(h * h, g2[:, :, None, None], b))
    y = F.conv2d(h, ga[6].weight, ga[6].bias, stride=2, padding=2)
    return torch.round(y - med), nz / tot
ref, d = run(0.0)
print(f"images {len(files)} | gamma non nuls a l'origine : {100*d:.1f} %")
for th in [1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]:
    s, d = run(th)
    print(f"seuil absolu {th:.0e} : gamma gardes {100*d:5.1f} % | symboles differents {int((s != ref).sum())} / {s.numel()}")
for th in [1e-3, 1e-2, 3e-2, 1e-1]:
    s, d = run(th, rel=True)
    print(f"seuil relatif {th:.0e} : gamma gardes {100*d:5.1f} % | symboles differents {int((s != ref).sum())} / {s.numel()}")
