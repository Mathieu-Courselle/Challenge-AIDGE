"""Planche avant / apres pour plusieurs images encodees par locod-cpu 4 (int8, CPU + FPGA) sur la carte.
Usage : python3 visuel_locod_multi.py N lat4_all.bin [resultats_locod4.txt] [sortie.png]
Colonnes : original | reconstruction PyTorch flottant | reconstruction a partir des latents de la carte.
Les canaux actifs (53 sur 192) ne sont pas fournis : ils sont retrouves en supposant l'ordre croissant des canaux
(appariement sur toutes les images a la fois) ; le controle d'ecart affiche valide cette hypothese."""
import sys, math, re
import numpy as np
import torch
from PIL import Image
import compressai.zoo as zoo
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = int(sys.argv[1]); lat_f = sys.argv[2]
res_f = next((a for a in sys.argv[3:] if a.endswith(".txt")), None)
out_f = next((a for a in sys.argv[3:] if a.endswith(".png")), "visuel_locod_multi.png")
net = zoo.bmshj2018_factorized(quality=3, pretrained=True).eval()
med = net.entropy_bottleneck._get_medians().detach().reshape(1, -1, 1, 1)
raw = np.fromfile(lat_f, dtype="<f4")
assert raw.size % (16 * N) == 0, "taille inattendue : %d valeurs pour %d images" % (raw.size, N)
n = raw.size // (16 * N)
V = raw.reshape(N, n, 16).astype(np.float64)

xs, yref = [], []
for k in range(N):
    im = np.asarray(Image.open("board_data/png4/img4_%d.png" % k).convert("RGB"), dtype=np.float32) / 255.0
    x = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        yref.append(net.g_a(x))
    xs.append(x)
Y = np.stack([y[0].reshape(192, 16).numpy() for y in yref]).astype(np.float64)       # N x 192 x 16

# appariement unique (les memes canaux pour toutes les images), indices croissants, par programmation dynamique
cost = sum(((V[k][:, None, :] - Y[k][None, :, :]) ** 2).sum(axis=2) for k in range(N))   # n x 192
INF = float("inf")
dp = np.full((n, 192), INF); prev = np.zeros((n, 192), dtype=int); dp[0] = cost[0]
for j in range(1, n):
    best, arg = INF, -1
    for c in range(192):
        if c > 0 and dp[j - 1][c - 1] < best:
            best, arg = dp[j - 1][c - 1], c - 1
        if best < INF:
            dp[j][c] = best + cost[j][c]; prev[j][c] = arg
c = int(np.argmin(dp[n - 1])); idx = [c]
for j in range(n - 1, 0, -1):
    c = int(prev[j][c]); idx.append(c)
idx = torch.tensor(idx[::-1], dtype=torch.long)
print("canaux actifs retrouves :", n, "| ecart max carte / PyTorch sur ces canaux : %.3f" % np.abs(V - Y[:, idx.numpy(), :]).max())


def psnr(a, b):
    m = torch.mean((a - b) ** 2).item()
    return 99.0 if m == 0 else 10 * math.log10(1.0 / m)


R = min(N, 6)      # la planche ne montre que les 6 premieres images ; le PSNR est calcule sur toutes
fig, ax = plt.subplots(R, 3, figsize=(8.6, 2.9 * R), dpi=120)
ax = np.atleast_2d(ax)
tot = []
for k in range(N):
    y = torch.zeros(1, 192, 4, 4)
    y[0, idx] = torch.from_numpy(V[k].reshape(n, 4, 4)).float()
    with torch.no_grad():
        rec_ref = net.g_s(torch.round(yref[k] - med) + med).clamp(0, 1)
        rec_car = net.g_s(torch.round(y - med) + med).clamp(0, 1)
    nd = int((torch.round(y - med) != torch.round(yref[k] - med)).sum())
    p_ref, p_car = psnr(rec_ref, xs[k]), psnr(rec_car, xs[k])
    tot.append((p_ref, p_car, nd))
    print("image %d : PSNR PyTorch %.2f dB | carte %.2f dB | symboles differents %d / 3072" % (k, p_ref, p_car, nd))
    for a, im, t in (zip(ax[k], (xs[k], rec_ref, rec_car),
                        ("Original", "PyTorch flottant : %.2f dB" % p_ref, "Carte (int8, CPU+FPGA) : %.2f dB" % p_car)) if k < R else []):
        a.imshow(im[0].permute(1, 2, 0).numpy(), interpolation="nearest"); a.axis("off")
        a.set_title(t if k == 0 or t != "Original" else "Original", fontsize=8)
        if k > 0 and t != "Original":
            a.set_title("%.2f dB" % (p_ref if "PyTorch" in t else p_car), fontsize=8)
fig.tight_layout(); fig.savefig(out_f)
a = np.array(tot)
print("moyenne : PyTorch %.2f dB | carte %.2f dB | symboles differents %.1f / 3072" % (a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean()))
print("planche enregistree :", out_f)

if res_f:
    blocs = open(res_f).read().split("=== image")[1:]
    lignes = {"A": [], "B": [], "C": [], "D": []}
    for b in blocs:
        for L in "ABCD":
            m = re.search(r"^%s\..*?:\s+([\d.]+) ms" % L, b, re.M)
            if m: lignes[L].append(float(m.group(1)))
    print("\nTemps moyens de l'encodeur sur la carte (%d images) :" % len(blocs))
    for L, nom in (("A", "flottant, tout CPU"), ("B", "int8, CPU seul"), ("C", "int8, FPGA seul"), ("D", "int8, FPGA + CPU")):
        if lignes[L]: print("  %s. %-20s %.1f ms (min %.1f, max %.1f)" % (L, nom, np.mean(lignes[L]), min(lignes[L]), max(lignes[L])))
