"""Avant / apres compression d'une photo (vraie compression : flux rANS, taille reelle en octets).

Usage : python3 visuel_photo.py photo.jpg [largeur=512] [poids_affines.pth] [sortie.png]

Produit deux figures :
  sortie.png      photo reduite a la largeur demandee : original | qualite 3 | qualite 6 | (qualite 3 affine si .pth donne)
  sortie_64.png   la meme photo en 64x64 (taille traitee par la carte) : original | qualite 3 decodee
Pour chaque version : octets, bits par pixel, taux de compression (par rapport a 24 bits/pixel brut), PSNR."""
import sys, math, os
import torch, torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
import compressai.zoo as zoo
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

photo = sys.argv[1]
largeur = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 512
poids = next((a for a in sys.argv[2:] if a.endswith(".pth")), None)
sortie = next((a for a in sys.argv[2:] if a.endswith(".png")), "visuel_photo.png")
sortie64 = sortie[:-4] + "_64.png"
tt = transforms.ToTensor()


def charge_modele(q, fichier=None):
    net = zoo.bmshj2018_factorized(quality=q, pretrained=True).eval()
    if fichier:
        sd = torch.load(fichier, map_location="cpu")
        for nom in ("_quantized_cdf", "_offset", "_cdf_length"):
            getattr(net.entropy_bottleneck, nom).resize_(sd["entropy_bottleneck." + nom].shape)
        net.load_state_dict(sd)
    net.update(force=True)
    return net


def comprime(net, x):
    """x : 1x3xHxW dans [0,1] -> (image decodee, octets du flux)"""
    h, w = x.shape[2:]
    H, W = (h + 63) // 64 * 64, (w + 63) // 64 * 64
    with torch.no_grad():
        out = net.compress(F.pad(x, (0, W - w, 0, H - h), mode="replicate"))
        xh = net.decompress(out["strings"], out["shape"])["x_hat"].clamp(0, 1)[:, :, :h, :w]
    return xh, len(out["strings"][0][0]) + 4


def psnr(a, b):
    m = torch.mean((a - b) ** 2).item()
    return 99.0 if m == 0 else 10 * math.log10(1.0 / m)


def etiquette(titre, x, xh, octets):
    h, w = x.shape[2:]
    bpp = 8 * octets / (h * w)
    return "%s\n%d octets | %.3f bpp | %.0f:1 | %.1f dB" % (titre, octets, bpp, 24 / bpp, psnr(xh, x))


im = Image.open(photo).convert("RGB")
grande = im.resize((largeur, round(im.height * largeur / im.width)), Image.LANCZOS)
x = tt(grande).unsqueeze(0)
h, w = x.shape[2:]
panneaux = [("Original (%dx%d, 24 bits/pixel = %d octets)" % (w, h, 3 * w * h), x)]
for titre, net in [("Qualite 3 (modele d'origine)", charge_modele(3)), ("Qualite 6 (modele d'origine)", charge_modele(6))] + \
                  ([("Qualite 3 affine sur notre dataset", charge_modele(3, poids))] if poids else []):
    xh, o = comprime(net, x)
    panneaux.append((etiquette(titre, x, xh, o), xh))
    print(panneaux[-1][0].replace("\n", " : "))

fig, ax = plt.subplots(1, len(panneaux), figsize=(4.6 * len(panneaux), 4.2), dpi=130)
for a, (t, img) in zip(ax, panneaux):
    a.imshow(img[0].permute(1, 2, 0).numpy()); a.set_title(t, fontsize=8); a.axis("off")
fig.tight_layout(); fig.savefig(sortie); print("enregistre :", sortie)

# version 64x64 : ce que la carte traite
p64 = ImageOps.fit(im, (64, 64), Image.LANCZOS)
x64 = tt(p64).unsqueeze(0)
xh64, o64 = comprime(charge_modele(3), x64)
fig, ax = plt.subplots(1, 2, figsize=(8, 4.2), dpi=130)
ax[0].imshow(x64[0].permute(1, 2, 0).numpy(), interpolation="nearest"); ax[0].set_title("Original 64x64 (12 288 octets)", fontsize=9)
ax[1].imshow(xh64[0].permute(1, 2, 0).numpy(), interpolation="nearest"); ax[1].set_title(etiquette("Qualite 3 decodee", x64, xh64, o64), fontsize=9)
for a in ax: a.axis("off")
fig.tight_layout(); fig.savefig(sortie64); print("enregistre :", sortie64)
