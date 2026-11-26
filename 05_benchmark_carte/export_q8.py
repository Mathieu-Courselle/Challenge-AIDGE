"""Prepare le banc de la carte pour bmshj2018_factorized de qualite ELEVEE (6 a 8) avec la methode int8 de l'equipe :
  g_a : conv0 en flottant (entree exacte) ; conv2/4/6 en int8 avec echelle PAR CANAL D'ENTREE (percentile 99,99 sur N_CALIB images
        de train, compensee dans les poids, poids int8 par canal de sortie) ; GDN et decodeur g_s en flottant.
Produit dans le dossier de sortie (lu par balle.c) :
  weights.bin  poids flottants + tables du codeur entropique      int8.bin  couches int8 par canal (format QI8B)
  images.bin   N images 64x64 RGB (uint8) de test/               ref.csv   resultats PC avec le MEME int8 simule (octets, PSNR, temps)
  check.bin    symboles + image reconstruite de l'image 0 (simulation int8 du PC), pour la ligne VERIF de balle.c
Usage (venv-cai actif, dans 05_benchmark_carte) :
    python3 export_q8.py [N=200] [qualite=8] [dossier_sortie=board_data_q8] [racine_dataset=~/DataSet] [N_CALIB=1000]
Puis :  QUAL=8 INT8=1 DATA=board_data_q8 bash lancer_banc.sh 200"""
import sys, os, glob, random, math, time
import numpy as np, torch, torch.nn as nn
from PIL import Image, ImageOps
from compressai.zoo import bmshj2018_factorized
from compressai.layers import GDN
from balle_format import write_weights, write_int8_pc, quantifie_par_canal

N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 200
Q = int(sys.argv[2]) if len(sys.argv) > 2 else 8
OUT = sys.argv[3] if len(sys.argv) > 3 else "board_data_q8"
RACINE = os.path.expanduser(sys.argv[4]) if len(sys.argv) > 4 else os.path.expanduser("~/DataSet")
N_CALIB = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
PRETRAINED = os.environ.get("BALLE_SANS_POIDS_PRETRAINED", "") == ""   # =1 : modele aleatoire (test sans telechargement)
os.makedirs(OUT, exist_ok=True)

def liste(d): return sorted(glob.glob(os.path.join(d, "**", "*.png"), recursive=True))
def charge(f): return np.asarray(ImageOps.fit(Image.open(f).convert("RGB"), (64, 64), Image.LANCZOS), dtype=np.uint8)
def tens(im): return torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

net = bmshj2018_factorized(quality=Q, pretrained=PRETRAINED).eval()
net.update(force=True)
eb = net.entropy_bottleneck
np32 = lambda t: t.detach().cpu().numpy().astype(np.float32)
def gdn_params(g):
    with torch.no_grad(): return np32(g.gamma_reparam(g.gamma)), np32(g.beta_reparam(g.beta))

convs_a = [(np32(m.weight), np32(m.bias)) for m in net.g_a if isinstance(m, nn.Conv2d)]
gdns_a = [gdn_params(m) for m in net.g_a if isinstance(m, GDN)]
convs_s = [(np32(m.weight), np32(m.bias)) for m in net.g_s if isinstance(m, nn.ConvTranspose2d)]
gdns_s = [gdn_params(m) for m in net.g_s if isinstance(m, GDN)]
medians = np32(eb._get_medians()).reshape(-1)
offsets = eb._offset.detach().cpu().numpy().astype(np.int32).reshape(-1)
cdf_len = eb._cdf_length.detach().cpu().numpy().astype(np.int32).reshape(-1)
cdf = eb._quantized_cdf.detach().cpu().numpy().astype(np.int32)
assert len(convs_a) == 4 and len(convs_s) == 4 and len(gdns_a) == 3 and len(gdns_s) == 3
assert all(int(cdf[c, cdf_len[c] - 1]) == 65536 for c in range(len(cdf_len))), "tables CDF inattendues"
write_weights(os.path.join(OUT, "weights.bin"), convs_a, gdns_a, convs_s, gdns_s, medians, offsets, cdf_len, cdf)
print("poids flottants ecrits : N=%d M=%d longueur max des CDF=%d" % (convs_a[0][0].shape[0], convs_a[3][0].shape[0], cdf.shape[1]))

test, train = liste(os.path.join(RACINE, "test")), liste(os.path.join(RACINE, "train"))
if not test: sys.exit("aucune image dans %s/test (donner la racine du dataset en 4e argument)" % RACINE)
pool = train if len(train) >= N_CALIB else test
calib_files = random.Random(0).sample(pool, min(N_CALIB, len(pool)))
print("calibration : %d images (%s)" % (len(calib_files), "train" if pool is train else "test, faute de train"))

# ---- 1. statistiques d'activation par canal d'entree de conv2/4/6 (entrees des convolutions 1 a 3 de g_a)
mods = [m for m in net.g_a.modules() if isinstance(m, nn.Conv2d)]
stock = {id(m): [] for m in mods[1:]}
def hook(m, inp):
    if id(m) in stock: stock[id(m)].append(inp[0].detach().abs().reshape(inp[0].shape[1], -1).half())
hs = [m.register_forward_pre_hook(hook) for m in mods]
with torch.no_grad():
    for f in calib_files: net.g_a(tens(charge(f)))
for h in hs: h.remove()
sa = []
for m in mods[1:]:
    v = torch.cat(stock[id(m)], dim=1)
    sa.append((torch.stack([torch.quantile(v[c].float(), 0.9999) for c in range(v.shape[0])]) / 127).clamp_min(1e-8).numpy())
del stock

# ---- 2. couches int8 (fichier) et MEME simulation dans le modele PyTorch (reference PC)
couches = []
for i, m in enumerate(mods[1:]):
    wq, sc, invc = quantifie_par_canal(convs_a[i + 1][0], sa[i])
    couches.append((wq, sc, invc))
    m.weight.data.copy_(torch.from_numpy(wq.astype(np.float32) * sc[:, None, None, None]))
    m._sa = torch.from_numpy(sa[i]).view(1, -1, 1, 1)
    m.register_forward_pre_hook(lambda mod, inp: (torch.clamp(torch.round(inp[0] / mod._sa), -127, 127),))
write_int8_pc(os.path.join(OUT, "int8.bin"), couches)
print("int8.bin ecrit : 3 couches int8 par canal (conv2, conv4, conv6)")

# ---- 3. images, reference PC (int8 simule), verification de l'image 0
random.seed(0)
files = random.sample(test, min(N_IMG, len(test)))
raw, rows = [], []
with torch.no_grad():
    for i, f in enumerate(files):
        im = charge(f); raw.append(im); x = tens(im)
        t0 = time.perf_counter(); out = net.compress(x); t1 = time.perf_counter()
        rec = net.decompress(out["strings"], out["shape"])["x_hat"].clamp(0, 1); t2 = time.perf_counter()
        nb = len(out["strings"][0][0])
        mse = max(torch.mean((x - rec) ** 2).item(), 1e-10)
        rows.append((i, nb, -10 * math.log10(mse), (t1 - t0) * 1000, (t2 - t1) * 1000))
        if i == 0:
            y = net.g_a(x); med = eb._get_medians().detach().reshape(1, -1, 1, 1)
            sym = torch.round(y - med).to(torch.int32).reshape(-1).numpy()
            with open(os.path.join(OUT, "check.bin"), "wb") as fc:
                fc.write(sym.astype("<i4").tobytes())
                fc.write(rec[0].permute(1, 2, 0).contiguous().numpy().astype("<f4").tobytes())
np.stack(raw).tofile(os.path.join(OUT, "images.bin"))
with open(os.path.join(OUT, "ref.csv"), "w") as fr:
    fr.write("idx,bytes,psnr,enc_ms,dec_ms\n")
    for r in rows: fr.write("%d,%d,%.4f,%.3f,%.3f\n" % (r[0], r[1], r[2], r[3], r[4]))
a = np.array(rows)
print("%d images | PC (int8 simule) : octets moy %.1f | taux %.1f %% | PSNR moy %.2f dB" % (len(rows), a[:, 1].mean(), 100 * a[:, 1].mean() / 12288, a[:, 2].mean()))
print("fichiers dans", OUT, ":", ", ".join(sorted(os.listdir(OUT))))
