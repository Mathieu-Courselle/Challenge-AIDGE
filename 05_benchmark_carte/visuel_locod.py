"""Decode sur le PC les latents calcules sur la carte par locod-cpu (int8, CPU + FPGA) et montre l'image :
original | reconstruction PyTorch (flottant) | reconstruction a partir des latents de la carte.

Usage : python3 visuel_locod.py image.png latents.bin [canaux_latents.json] [sortie.png]
  image.png          l'image donnee a locod-cpu (64x64)
  latents.bin        fichier de latents ecrit par locod-cpu (float32 ; 192x4x4 ou seulement les canaux actifs)
  canaux_latents.json  liste des canaux actifs (necessaire si le fichier ne contient que les canaux actifs)
Hypothese : le fichier contient la sortie de g_a (valeurs continues) ; on arrondit par rapport aux medianes du
modele d'entropie, comme le fait le codeur."""
import sys, json, math
import numpy as np
import torch
from PIL import Image
import compressai.zoo as zoo
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

img_f, lat_f = sys.argv[1], sys.argv[2]
json_f = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3].endswith(".json") else None
out_f = sys.argv[-1] if sys.argv[-1].endswith(".png") and sys.argv[-1] != img_f else "visuel_locod.png"

x = torch.from_numpy(np.asarray(Image.open(img_f).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
net = zoo.bmshj2018_factorized(quality=3, pretrained=True).eval()
med = net.entropy_bottleneck._get_medians().detach().reshape(1, -1, 1, 1)


def psnr(a, b):
    m = torch.mean((a - b) ** 2).item()
    return 99.0 if m == 0 else 10 * math.log10(1.0 / m)


raw = np.fromfile(lat_f, dtype="<f4")
with torch.no_grad():
    y_ref = net.g_a(x)
if raw.size == 192 * 16:
    y = torch.from_numpy(raw.reshape(1, 192, 4, 4).copy())
    actifs = "192 canaux"
else:
    assert raw.size % 16 == 0, "taille de latents inattendue : %d valeurs" % raw.size
    n = raw.size // 16
    idx = None
    if json_f:
        j = json.load(open(json_f))
        if isinstance(j, dict):
            j = next((v for v in j.values() if isinstance(v, list) and len(v) == n), None)
        idx = j
        src = "JSON"
    if idx is None:
        # secours : les canaux sont supposes ecrits dans l'ordre croissant ; on choisit, par programmation dynamique,
        # les n numeros croissants dont les valeurs PyTorch sont les plus proches de celles de la carte
        V = raw.reshape(n, 16).astype(np.float64)
        Y = y_ref[0].reshape(192, 16).numpy().astype(np.float64)
        cost = ((V[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2)          # n x 192
        INF = float("inf")
        dp = np.full((n, 192), INF); prev = np.zeros((n, 192), dtype=int)
        dp[0] = cost[0]
        for k in range(1, n):
            best, arg = INF, -1
            for c in range(192):
                if c > 0 and dp[k - 1][c - 1] < best:
                    best, arg = dp[k - 1][c - 1], c - 1
                if best < INF:
                    dp[k][c] = best + cost[k][c]; prev[k][c] = arg
        c = int(np.argmin(dp[n - 1])); idx = [c]
        for k in range(n - 1, 0, -1):
            c = int(prev[k][c]); idx.append(c)
        idx = idx[::-1]
        src = "apparies a PyTorch par ordre croissant (pas de JSON)"
    assert len(idx) == n
    y = torch.zeros(1, 192, 4, 4)
    y[0, torch.tensor(idx, dtype=torch.long)] = torch.from_numpy(raw.reshape(n, 4, 4).copy())
    actifs = "%d canaux actifs sur 192 (%s)" % (n, src)
    ecart = (y[0, torch.tensor(idx, dtype=torch.long)] - y_ref[0, torch.tensor(idx, dtype=torch.long)]).abs().max().item()
    print("controle : ecart max entre les valeurs de la carte et PyTorch sur ces canaux : %.3f" % ecart)
print("latents lus :", actifs, "| proportion de valeurs proches d'un entier : %.1f %%" % (100 * np.mean(np.abs(raw - np.round(raw)) < 1e-3)))

with torch.no_grad():
    rec_ref = net.g_s(torch.round(y_ref - med) + med).clamp(0, 1)
    rec_carte = net.g_s(torch.round(y - med) + med).clamp(0, 1)
print("symboles differents carte / PyTorch : %d sur %d" % (
    int((torch.round(y - med) != torch.round(y_ref - med)).sum()), 192 * 16))
p_ref, p_car = psnr(rec_ref, x), psnr(rec_carte, x)
print("PSNR PyTorch flottant : %.2f dB | PSNR latents de la carte : %.2f dB" % (p_ref, p_car))

fig, ax = plt.subplots(1, 3, figsize=(10, 3.8), dpi=150)
for a, im, t in zip(ax, (x, rec_ref, rec_carte),
                    ("Original", "PyTorch flottant\n%.2f dB" % p_ref, "Latents de la carte (int8, CPU+FPGA)\n%.2f dB" % p_car)):
    a.imshow(im[0].permute(1, 2, 0).numpy(), interpolation="nearest")
    a.set_title(t, fontsize=9); a.axis("off")
fig.tight_layout(); fig.savefig(out_f)
print("image enregistree :", out_f)
