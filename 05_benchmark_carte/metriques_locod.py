"""Tableau des metriques du concours pour la chaine de l'equipe (locod-cpu, FPGA) :
  - temps : lus dans les sorties de la carte (locod_data/flux_resultats.txt et flux_diag.txt, produits par lancer_flux.sh)
  - taux, PSNR, SSIM : calcules sur PC a partir des latents rendus par la carte (locod_data/latents_flux.bin) :
      codage des octets par le codeur entropique de CompressAI, decodage par g_s de PyTorch (locod-cpu ne fait que l'encodeur g_a)
  - colonne "PyTorch float" : meme calcul avec le modele d'origine, sans la carte.
Usage (venv-cai actif, dans 05_benchmark_carte, apres bash lancer_flux.sh N) :  python3 metriques_locod.py N"""
import sys, os, re, math
import numpy as np
import torch
from PIL import Image
import compressai.zoo as zoo

N = int(sys.argv[1]); D = "locod_data/"
raw = np.fromfile(D + "latents_flux.bin", dtype="<f4")
assert raw.size % (16 * N) == 0, "taille inattendue : %d valeurs pour %d images (lancer_flux.sh doit avoir tourne avec le meme N)" % (raw.size, N)
n = raw.size // (16 * N); V = raw.reshape(N, n, 16).astype(np.float64)
# qualite du modele : variable QUAL, sinon deduite du nombre de canaux actifs rendus par la carte (qualite 3 : 53 actifs sur 192 ; qualite 8 : 275 actifs sur 320)
QUAL = int(os.environ["QUAL"]) if os.environ.get("QUAL") else (8 if n > 192 else 3)
net = zoo.bmshj2018_factorized(quality=QUAL, pretrained=True).eval(); net.update(force=True)
med = net.entropy_bottleneck._get_medians().detach().reshape(1, -1, 1, 1)
M = med.shape[1]
assert n <= M, "la carte rend %d canaux actifs mais le modele de qualite %d n'en a que %d (QUAL=... pour forcer la qualite)" % (n, QUAL, M)
print("modele de reference : qualite %d (%d canaux) ; la carte rend %d canaux actifs par image" % (QUAL, M, n))

# ---- images et latents de reference ----
xs, yref, ims = [], [], []
for k in range(N):
    im = np.asarray(Image.open("board_data/png4/img4_%d.png" % k).convert("RGB"), dtype=np.uint8)
    x = torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad(): yref.append(net.g_a(x))
    xs.append(x); ims.append(im)
Y = np.stack([y[0].reshape(M, 16).numpy() for y in yref]).astype(np.float64)

# ---- appariement des canaux actifs (memes canaux pour toutes les images, ordre croissant) ----
cost = sum(((V[k][:, None, :] - Y[k][None, :, :]) ** 2).sum(axis=2) for k in range(N))
INF = float("inf"); dp = np.full((n, M), INF); prev = np.zeros((n, M), dtype=int); dp[0] = cost[0]
for j in range(1, n):
    best, arg = INF, -1
    for c in range(M):
        if c > 0 and dp[j - 1][c - 1] < best: best, arg = dp[j - 1][c - 1], c - 1
        if best < INF: dp[j][c] = best + cost[j][c]; prev[j][c] = arg
c = int(np.argmin(dp[n - 1])); idx = [c]
for j in range(n - 1, 0, -1): c = int(prev[j][c]); idx.append(c)
idx = torch.tensor(idx[::-1], dtype=torch.long)

# ---- metriques ----
def _filtre(x, k):
    from numpy.lib.stride_tricks import sliding_window_view as sw
    x = sw(x, len(k), axis=0); x = (x * k).sum(-1); x = sw(x, len(k), axis=1); return (x * k).sum(-1)
def ssim(a, b, gauss):
    if gauss: t = np.arange(11) - 5; k = np.exp(-t ** 2 / (2 * 1.5 ** 2)); k /= k.sum()
    else: k = np.ones(7) / 7
    c1, c2 = 0.01 ** 2, 0.03 ** 2; out = []
    for ch in range(3):
        x, y = a[:, :, ch].astype(np.float64), b[:, :, ch].astype(np.float64)
        mx, my = _filtre(x, k), _filtre(y, k)
        sxx, syy, sxy = _filtre(x * x, k) - mx * mx, _filtre(y * y, k) - my * my, _filtre(x * y, k) - mx * my
        if not gauss: cv = 49.0 / 48.0; sxx, syy, sxy = sxx * cv, syy * cv, sxy * cv
        out.append((((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))).mean())
    return float(np.mean(out))
def psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b) ** 2)); return 100.0 if m < 1e-10 else 10 * math.log10(1.0 / m)
def psnr_canaux(a, b):
    """PSNR officiel : sur les uint8, PSNR de chaque canal R, V, B puis moyenne ; image identique : 360 dB (a, b dans [0, 1] issus d'uint8)."""
    t = []
    for ch in range(3):
        m_ = float(np.mean((np.round(a[:, :, ch] * 255) - np.round(b[:, :, ch] * 255)) ** 2))
        t.append(360.0 if m_ <= 0 else 10 * math.log10(255.0 ** 2 / m_))
    return float(np.mean(t))
def mesure(k, y192):
    """octets + qualite pour l'image k, a partir des M canaux de latents y192 (1,M,4,4)."""
    with torch.no_grad():
        octets = len(net.entropy_bottleneck.compress(y192)[0])
        rec = net.g_s(torch.round(y192 - med) + med).clamp(0, 1)
    r8 = np.round(rec[0].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    a, b = ims[k] / 255.0, r8 / 255.0
    return octets, psnr(a, b), ssim(a, b, False), ssim(a, b, True), psnr_canaux(a, b)

res = {"carte": [], "ref": []}
for k in range(N):
    y = torch.full((1, M, 4, 4), 0.0) + med                       # canaux inactifs = mediane (symbole 0)
    y[0, idx] = torch.from_numpy(V[k].reshape(n, 4, 4)).float()
    res["carte"].append(mesure(k, y))
    res["ref"].append(mesure(k, yref[k]))
def moy(r):
    a = np.array(r); b, p, s7, sg, pc = a.mean(0)
    return {"octets": b, "taux": 100 * b / 12288, "psnr": p, "s7": s7, "sg": sg, "p7": float((a[:, 1] * a[:, 2]).mean()), "pg": float((a[:, 1] * a[:, 3]).mean()),
            "pc": pc, "officiel": pc * sg, "variante": p * sg}
C, R = moy(res["carte"]), moy(res["ref"])
nd = np.mean([int((torch.round(torch.zeros(1, M, 4, 4).index_copy(1, idx, torch.from_numpy(V[k].reshape(1, n, 4, 4)).float() - med[:, idx]) )
                  != torch.round(yref[k] - med)).sum()) for k in range(N)])

# ---- temps lus dans les sorties de la carte ----
def lit(fichier):
    try: return open(D + fichier).read()
    except OSError: return ""
flux = [float(m.group(1)) for m in re.finditer(r"flux de \d+ images : [\d.]+ ms au total, ([\d.]+) ms par image[^)]*PART_CPU dynamique", lit("flux_resultats.txt"))]
tD = re.search(r"^D\. [^:]*:\s+([\d.]+) ms", lit("flux_diag.txt"), re.M)
tB = re.search(r"^B\. [^:]*:\s+([\d.]+) ms", lit("flux_diag.txt"), re.M)
nparam = sum(p.numel() for nm, p in net.named_parameters() if "entropy_bottleneck" not in nm)
nconv = sum(p.numel() for nm, p in net.named_parameters() if nm.endswith(".weight") and p.dim() == 4)

print("\n=============== RESULTATS : chaine de l'equipe (locod-cpu + FPGA), %d images 64x64, mesures sur la carte ===============" % N)
print("%-40s %-16s %-16s %s" % ("Metrique", "Carte", "PyTorch float", "Ce qui est mesure"))
print("-" * 140)
def lig(a, b, c, d): print("%-40s %-16s %-16s %s" % (a, b, c, d))
if flux: lig("Duree de compression (flux, moyenne)", "%.3f s" % (np.mean(flux) / 1000), "-", "encodeur g_a par image, FPGA + CPU, %d images a la chaine (%d mesures), sans codage des octets" % (N, len(flux)))
if tD: lig("Duree de compression (image seule)", "%.3f s" % (float(tD.group(1)) / 1000), "-", "encodeur g_a, FPGA + CPU (configuration D), une image, sans codage des octets")
if tB: lig("Duree de compression (CPU seul)", "%.3f s" % (float(tB.group(1)) / 1000), "-", "encodeur g_a, int8 sur les deux coeurs (configuration B), sans FPGA")
lig("Taux de compression", "%.2f %%" % C["taux"], "%.2f %%" % R["taux"], "octets compresses (codeur entropique CompressAI sur les latents) / 12288 octets bruts, moyenne")
lig("Octets par image", "%.1f" % C["octets"], "%.1f" % R["octets"], "moyenne")
lig("PSNR", "%.2f dB" % C["psnr"], "%.2f dB" % R["psnr"], "image d'origine contre image decodee par g_s de PyTorch (8 bits), moyenne")
lig("SSIM (fenetre 7x7)", "%.4f" % C["s7"], "%.4f" % R["s7"], "SSIM a fenetre uniforme 7x7 (reglage skimage), moyenne")
lig("SSIM (gaussienne 11x11)", "%.4f" % C["sg"], "%.4f" % R["sg"], "SSIM a fenetre gaussienne 11x11 (reglage pytorch_msssim), moyenne")
lig("SCORE OFFICIEL PSNR x SSIM", "%.2f" % C["officiel"], "%.2f" % R["officiel"], "produit des moyennes : PSNR moyen (3 canaux, uint8) x SSIM gaussien moyen (pytorch_msssim, data_range 1)")
lig("PSNR (moyenne des 3 canaux)", "%.2f dB" % C["pc"], "%.2f dB" % R["pc"], "PSNR de chaque canal RVB puis moyenne, moyenne sur les images")
lig("Variante : PSNR global x SSIM", "%.2f" % C["variante"], "%.2f" % R["variante"], "produit des moyennes avec le PSNR calcule sur la MSE des 3 canaux reunis")
lig("PSNR x SSIM (SSIM 7x7)", "%.2f" % C["p7"], "%.2f" % R["p7"], "moyenne sur les images du produit PSNR x SSIM")
lig("PSNR x SSIM (SSIM gaussienne)", "%.2f" % C["pg"], "%.2f" % R["pg"], "moyenne sur les images du produit PSNR x SSIM")
lig("Symboles differents de PyTorch", "%.1f / %d" % (nd, M * 16), "0", "latents arrondis de la carte contre ceux de PyTorch, moyenne")
lig("Nombre de parametres", "%d" % nparam, "%d" % nparam, "poids et biais des convolutions + GDN (hors tables d'entropie), meme modele")
lig("Memoire du modele (float32)", "%.0f kB" % (nparam * 4 / 1024), "%.0f kB" % (nparam * 4 / 1024), "parametres x 4 octets")
lig("Memoire du modele (int8, estimation)", "%.0f kB" % ((nconv + (nparam - nconv) * 4) / 1024), "-", "poids de convolution sur 1 octet ; biais et GDN en float32")
print("=" * 140)
