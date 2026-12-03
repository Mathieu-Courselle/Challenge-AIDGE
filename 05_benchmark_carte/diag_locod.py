"""Diagnostic de la chaine de l'equipe (locod-cpu + FPGA) : d'ou vient la perte de qualite ? SANS relancer la carte.
Utilise locod_data/latents_flux.bin (rendu par lancer_flux.sh / mesure_locod_complete.sh) et board_data/png4/img4_k.png.
Compare, avec la definition officielle (produit des moyennes ; PSNR moyen des 3 canaux sur uint8 ; SSIM gaussien 11x11 data_range 1) :
  (a) PyTorch float, 320 canaux                                      = reference
  (b) PyTorch float, mais SEULS les canaux actifs de la carte gardes = effet du TRI des canaux (275 sur 320), sans quantification
  (c) latents rendus par la carte (g_s PyTorch)                      = chaine complete
  (b) - (a) : perte due au tri des canaux ; (c) - (b) : perte due a la quantification int8 / au FPGA.
Il verifie aussi l'appariement des canaux (erreur par canal, histogramme des ecarts de symboles).
Usage (venv-cai, dans 05_benchmark_carte) :   python3 diag_locod.py N        (N = nombre d'images du dernier run ; QUAL=8 par defaut si > 192 canaux)"""
import sys, os, math
import numpy as np, torch
from PIL import Image
import compressai.zoo as zoo

N = int(sys.argv[1]); D = "locod_data/"
raw = np.fromfile(D + "latents_flux.bin", dtype="<f4")
assert raw.size % (16 * N) == 0, "taille inattendue : lancer avec le meme N que le run"
n = raw.size // (16 * N); V = raw.reshape(N, n, 16).astype(np.float64)
QUAL = int(os.environ["QUAL"]) if os.environ.get("QUAL") else (8 if n > 192 else 3)
net = zoo.bmshj2018_factorized(quality=QUAL, pretrained=True).eval(); net.update(force=True)
med = net.entropy_bottleneck._get_medians().detach().reshape(1, -1, 1, 1); M = med.shape[1]
print("qualite %d (%d canaux) ; la carte rend %d canaux actifs par image ; %d images" % (QUAL, M, n, N))

ims, yref = [], []
for k in range(N):
    im = np.asarray(Image.open("board_data/png4/img4_%d.png" % k).convert("RGB"), dtype=np.uint8)
    x = torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad(): yref.append(net.g_a(x))
    ims.append(im)
Y = np.stack([y[0].reshape(M, 16).numpy() for y in yref]).astype(np.float64)

# appariement (meme methode que metriques_locod.py : sous-suite croissante des canaux du modele)
cost = sum(((V[k][:, None, :] - Y[k][None, :, :]) ** 2).sum(axis=2) for k in range(N))
INF = float("inf"); dp = np.full((n, M), INF); prev = np.zeros((n, M), dtype=int); dp[0] = cost[0]
for j in range(1, n):
    best, arg = INF, -1
    for c in range(M):
        if c > 0 and dp[j - 1][c - 1] < best: best, arg = dp[j - 1][c - 1], c - 1
        if best < INF: dp[j][c] = best + cost[j][c]; prev[j][c] = arg
c = int(np.argmin(dp[n - 1])); idx = [c]
for j in range(n - 1, 0, -1): c = int(prev[j][c]); idx.append(c)
idx = np.array(idx[::-1])
print("canaux gardes par la carte (indices du modele) : de %d a %d ; %d canaux ecartes : %s" % (
    idx.min(), idx.max(), M - n, sorted(set(range(M)) - set(idx.tolist()))[:40]))

# qualite de l'appariement
err = np.stack([V[k] - Y[k][idx] for k in range(N)])               # (N, n, 16)
rms = np.sqrt((err ** 2).mean(axis=(0, 2))); amp = np.sqrt((Y[:, idx, :] - med.numpy().reshape(1, -1, 1)[:, idx, :]).__pow__(2).mean(axis=(0, 2)))
print("\nerreur des latents de la carte (RMS) : moyenne %.3f | mediane %.3f | max %.3f  (amplitude moyenne des latents : %.2f)" % (rms.mean(), np.median(rms), rms.max(), amp.mean()))
pire = np.argsort(-rms)[:8]
print("canaux les plus ecartes (canal du modele, erreur RMS, amplitude) : " + " | ".join("%d: %.2f / %.2f" % (idx[j], rms[j], amp[j]) for j in pire))
sc = np.round(V - med.numpy().reshape(1, -1, 1)[:, idx, :]); sr = np.round(Y[:, idx, :] - med.numpy().reshape(1, -1, 1)[:, idx, :])
d = np.abs(sc - sr).astype(int)
print("ecart de symbole carte / PyTorch : 0 -> %.1f %% | 1 -> %.1f %% | 2 -> %.1f %% | >=3 -> %.1f %%" % tuple(100 * x for x in (
    (d == 0).mean(), (d == 1).mean(), (d == 2).mean(), (d >= 3).mean())))
perdus = np.mean([(np.round(Y[k] - med.numpy().reshape(1, -1, 1)[0]) != 0)[np.setdiff1d(np.arange(M), idx)].sum() for k in range(N)])
print("symboles non nuls dans les canaux ecartes par la carte : %.1f par image (en moyenne)" % perdus)

# ---- metriques officielles
def _f(x, k):
    from numpy.lib.stride_tricks import sliding_window_view as sw
    x = sw(x, len(k), axis=0); x = (x * k).sum(-1); x = sw(x, len(k), axis=1); return (x * k).sum(-1)
t = np.arange(11) - 5; KG = np.exp(-t ** 2 / (2 * 1.5 ** 2)); KG /= KG.sum()
def ssim_g(a, b):
    c1, c2 = 0.01 ** 2, 0.03 ** 2; out = []
    for ch in range(3):
        x, y = a[:, :, ch].astype(np.float64), b[:, :, ch].astype(np.float64)
        mx, my = _f(x, KG), _f(y, KG)
        sxx, syy, sxy = _f(x * x, KG) - mx * mx, _f(y * y, KG) - my * my, _f(x * y, KG) - mx * my
        out.append((((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))).mean())
    return float(np.mean(out))
def psnr_c(a, b):
    r = []
    for ch in range(3):
        m_ = float(np.mean((a[:, :, ch].astype(np.float64) - b[:, :, ch]) ** 2)); r.append(360.0 if m_ <= 0 else 10 * math.log10(255.0 ** 2 / m_))
    return float(np.mean(r))
def evalue(latents):                       # latents : liste de tenseurs (1, M, 4, 4)
    ps, ss = [], []
    for k in range(N):
        with torch.no_grad():
            rec = net.g_s(torch.round(latents[k] - med) + med).clamp(0, 1)
        r8 = np.round(rec[0].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        ps.append(psnr_c(ims[k], r8)); ss.append(ssim_g(ims[k] / 255.0, r8 / 255.0))
    return np.mean(ps), np.mean(ss), np.mean(ps) * np.mean(ss)
L_a = yref
L_b = []
for k in range(N):
    y = torch.full((1, M, 4, 4), 0.0) + med; i_t = torch.from_numpy(idx).long(); y[0, i_t] = yref[k][0][i_t]; L_b.append(y)
L_c = []
for k in range(N):
    y = torch.full((1, M, 4, 4), 0.0) + med; y[0, torch.from_numpy(idx).long()] = torch.from_numpy(V[k].reshape(n, 4, 4)).float(); L_c.append(y)
ra, rb, rc = evalue(L_a), evalue(L_b), evalue(L_c)
print("\n%-58s %8s %8s %12s" % ("(definition officielle, %d images)" % N, "PSNR", "SSIM", "SCORE"))
for nom, r in (("(a) PyTorch float, %d canaux" % M, ra), ("(b) PyTorch float, canaux de la carte seulement (%d)" % n, rb), ("(c) latents rendus par la carte", rc)):
    print("%-58s %8.2f %8.4f %12.2f" % (nom, r[0], r[1], r[2]))
print("\nperte due au TRI des canaux (b - a) : %+.2f | perte due a la QUANTIFICATION / au FPGA (c - b) : %+.2f | total (c - a) : %+.2f" % (rb[2] - ra[2], rc[2] - rb[2], rc[2] - ra[2]))
if rc[2] - rb[2] > -0.5: print("=> la chaine de la carte est fidele a son propre tri de canaux : la perte vient surtout du tri des canaux.")
elif rb[2] - ra[2] > -0.5: print("=> le tri des canaux ne coute presque rien : la perte vient de la quantification int8 / du FPGA.")
else: print("=> les deux contribuent a la perte.")
