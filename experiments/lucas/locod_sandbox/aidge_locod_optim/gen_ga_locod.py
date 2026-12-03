"""
Genere ga_locod.c (fichier UNIQUE, compatible locod.sh) a partir de :
  - l'export Aidge / Acetone optimise : export_aidge/bmshj2018-factorized/export_ga_acetone_optim
    (poids lus dans dnn/include/parameters, noyaux dnn/src/noyaux_ga.h, canaux_latents.json) ;
  - ga_locod_core.c (le programme) et lecture_image.c.

Etapes :
  1. relit les poids de l'export et verifie qu'un modele PyTorch equivalent redonne la sortie de
     reference de l'export (data/entree_ref.bin -> data/sortie_ref.bin) ;
  2. quantification int8 de conv2/4/6 (schema de quantif_balle.py, ameliore) :
     activations int8 avec une echelle PAR CANAL s_a[c] (centile 99,99 sur 1000 images de
     DataSet/train), compensee dans les poids : w' = w * s_a[c] ; poids int8 avec une echelle
     par canal de sortie ; accumulation int32 ; z = acc * s_w[o] + biais[o].
     Meme accelerateur qu'avec une echelle par couche, mais moins de perte : sur DataSet/test,
     0,3110 bpp / 30,43 dB (par canal) contre 0,3135 bpp / 30,41 dB (par couche), flottant
     0,3103 bpp / 30,45 dB ;
  3. qualite de compression sur DataSet/test (CompressAI : modele d'entropie et decodeur g_s) :
     g_a d'origine, g_a optimise flottant, g_a optimise int8 ;
  4. ecrit ga_locod.c (+ une image de test et les sorties attendues) et quantif_resultats.json.

Usage (dans Ubuntu) :
  . ~/aidge_project/venv_compressai/bin/activate
  python3 gen_ga_locod.py [indice_image_test] [nb_images_test]
"""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import glob
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_factorized

torch.set_grad_enabled(False)
ICI = os.path.dirname(os.path.abspath(__file__))
EXPORT = os.path.join(ICI, "..", "..", "export_aidge", "bmshj2018-factorized", "export_ga_acetone_optim")
if not os.path.isdir(EXPORT):
    EXPORT = os.path.join(RACINE, "export_aidge/bmshj2018-factorized/export_ga_acetone_optim")
DATA = DATASET
IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 0
N_TEST = int(sys.argv[2]) if len(sys.argv) > 2 else 1248
N_CAL = 1000

# ---------------------------------------------------------------- 1. poids de l'export
def lire_param(nom):
    txt = open(os.path.join(EXPORT, "dnn", "include", "parameters", nom + ".h"), encoding="utf8").read()
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    corps = txt[txt.index("{") + 1: txt.rindex("}")]
    return np.array([float.fromhex(v) for v in re.findall(r"-?0x[0-9a-fA-F.]+p[+-]?\d+", corps)], np.float32)

info = json.load(open(os.path.join(EXPORT, "canaux_latents.json")))
actifs = info["canaux_actifs"]
NL = len(actifs)
W = [lire_param(f"data_{k}_weight").reshape(-1, 3 if k == 0 else 128, 5, 5) for k in (0, 2, 4, 6)]
B = [lire_param(f"data_{k}_bias") for k in (0, 2, 4, 6)]
G = [lire_param(f"data_{k}_gamma").reshape(128, 128) for k in (1, 3, 5)]
BETA = [lire_param(f"data_{k}_beta") for k in (1, 3, 5)]
assert W[3].shape[0] == NL
Wt = [torch.from_numpy(w) for w in W]; Bt = [torch.from_numpy(b) for b in B]
Gt = [torch.from_numpy(g) for g in G]; BETAt = [torch.from_numpy(b) for b in BETA]
print(f"export : {os.path.normpath(EXPORT)} | {NL} canaux latents actifs | gamma non nuls :",
      [int((g != 0).sum()) for g in G])

def gdn(h, k):
    return h / torch.sqrt(F.conv2d(h * h, Gt[k][:, :, None, None], BETAt[k]))

def ga_float(x):
    h = F.conv2d(x, Wt[0], Bt[0], stride=2, padding=2)
    for k in range(3):
        h = F.conv2d(gdn(h, k), Wt[k + 1], Bt[k + 1], stride=2, padding=2)
    return h

x_ref = torch.from_numpy(np.fromfile(os.path.join(EXPORT, "data", "entree_ref.bin"), np.float32).reshape(1, 3, 64, 64))
y_ref = np.fromfile(os.path.join(EXPORT, "data", "sortie_ref.bin"), np.float32)
print(f"1) PyTorch (poids de l'export) / sortie de reference de l'export : ecart max "
      f"{np.abs(ga_float(x_ref).numpy().ravel() - y_ref).max():.2e}")

# ---------------------------------------------------------------- 2. quantification int8
def charger(files):
    return torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
                                      for f in files]).transpose(0, 3, 1, 2).copy())

train = sorted(glob.glob(f"{DATA}/train/*.png"))
test = sorted(glob.glob(f"{DATA}/test/*.png"))
rng = np.random.default_rng(0)
cal = charger([train[i] for i in rng.choice(len(train), N_CAL, replace=False)])
CENTILE = 99.99
acts, h = [], F.conv2d(cal, Wt[0], Bt[0], stride=2, padding=2)
for k in range(3):
    h = gdn(h, k)
    acts.append(h.abs().permute(1, 0, 2, 3).reshape(128, -1).numpy())
    h = F.conv2d(h, Wt[k + 1], Bt[k + 1], stride=2, padding=2)
S_ACT = np.stack([np.maximum(np.percentile(a, CENTILE, axis=1) / 127.0, 1e-8) for a in acts]).astype(np.float32)  # [3][128]
del acts, cal
INV_S = (np.float32(1.0) / S_ACT).astype(np.float32)   # le C multiplie par l'inverse (pas de division)
print(f"2) echelles d'activation par canal (centile {CENTILE}) : min / max par couche",
      [f"{s.min():.5f}/{s.max():.5f}" for s in S_ACT])

WQ, SC = [], []
for k, w in enumerate(W[1:]):
    w2 = (w * S_ACT[k][None, :, None, None]).astype(np.float32)      # echelle d'activation compensee
    s_w = (np.abs(w2).reshape(w2.shape[0], -1).max(1) / 127.0).astype(np.float32)
    WQ.append(np.clip(np.round(w2 / s_w[:, None, None, None]), -127, 127).astype(np.int8))
    SC.append(s_w)                                                    # z = acc * SC[o] + biais[o]
WQt = [torch.from_numpy(q.astype(np.float64)) for q in WQ]

# conv0 en entiers (chemin int8) : pixels 0..255 x poids int16 (une echelle par canal de sortie),
# somme int32 exacte, z0 = (float)acc * S0C[c] + B0[c]
s0w = (np.abs(W[0]).reshape(128, -1).max(1) / 32767.0).astype(np.float32)
W0Q16 = np.clip(np.round(W[0] / s0w[:, None, None, None]), -32767, 32767).astype(np.int16)
S0C = (s0w / np.float32(255.0)).astype(np.float32)
W0Q16t = torch.from_numpy(W0Q16.astype(np.float64))

def conv0_entier(x):
    px = torch.round(x.double() * 255.0)
    acc = F.conv2d(px, W0Q16t, stride=2, padding=2).float()             # entiers exacts
    return acc * torch.from_numpy(S0C)[None, :, None, None] + Bt[0][None, :, None, None]

def ga_int8(x):
    h = conv0_entier(x)
    for k in range(3):
        h = gdn(h, k)
        a = torch.clamp(torch.round(h * torch.from_numpy(INV_S[k])[None, :, None, None]), -127, 127)
        acc = F.conv2d(a.double(), WQt[k], stride=2, padding=2).float()      # entiers exacts
        h = acc * torch.from_numpy(SC[k])[None, :, None, None] + Bt[k + 1][None, :, None, None]
    return h

# ---------------------------------------------------------------- 3. qualite de compression
net = bmshj2018_factorized(quality=3, pretrained=True).eval()
med = net.entropy_bottleneck._get_medians().reshape(-1)

def vers_192(y53):
    y = med.reshape(1, -1, 1, 1).repeat(y53.shape[0], 1, 4, 4).clone()
    y[:, actifs] = y53
    return y

def evaluer(enc, x):
    bpp, psnr, sy = [], [], []
    for i in range(0, len(x), 128):
        xb = x[i:i + 128]
        y = enc(xb)
        y_hat, lik = net.entropy_bottleneck(y)
        xh = net.g_s(y_hat).clamp(0, 1)
        bpp.append(-torch.log2(lik).sum(dim=(1, 2, 3)) / (64 * 64))
        psnr.append(-10 * torch.log10(((xh - xb) ** 2).mean(dim=(1, 2, 3))))
        sy.append(torch.round(y - med.reshape(1, -1, 1, 1)))
    return torch.cat(bpp).mean().item(), torch.cat(psnr).mean().item(), torch.cat(sy)

tst = charger(test[:N_TEST])
r_o = evaluer(net.g_a, tst)
r_f = evaluer(lambda x: vers_192(ga_float(x)), tst)
r_q = evaluer(lambda x: vers_192(ga_int8(x)), tst)
n = r_o[2].numel()
print(f"3) qualite sur {len(tst)} images de test 64x64 :")
print(f"   g_a d'origine (CompressAI)  : {r_o[0]:.4f} bpp | PSNR {r_o[1]:.3f} dB")
print(f"   optimise Aidge, flottant    : {r_f[0]:.4f} bpp | PSNR {r_f[1]:.3f} dB | symboles differents de l'origine : {int((r_f[2] != r_o[2]).sum())} / {n}")
print(f"   optimise Aidge, int8        : {r_q[0]:.4f} bpp | PSNR {r_q[1]:.3f} dB | symboles differents de l'origine : {int((r_q[2] != r_o[2]).sum())} / {n}")
json.dump({"s_act": S_ACT.tolist(), "images_test": len(tst),
           "origine": {"bpp": r_o[0], "psnr": r_o[1]},
           "flottant": {"bpp": r_f[0], "psnr": r_f[1], "symboles_differents": int((r_f[2] != r_o[2]).sum())},
           "int8": {"bpp": r_q[0], "psnr": r_q[1], "symboles_differents": int((r_q[2] != r_o[2]).sum())},
           "symboles_total": n}, open(os.path.join(ICI, "quantif_resultats.json"), "w"), indent=1)
del tst

# ---------------------------------------------------------------- 4. ecriture de ga_locod.c
f_img = test[IDX]
img = np.asarray(Image.open(f_img).convert("RGB"), np.uint8).transpose(2, 0, 1).copy()
x = torch.from_numpy(img).float()[None] / 255.0
yf, yq = ga_float(x)[0].numpy().ravel(), ga_int8(x)[0].numpy().ravel()

def fl(nom, a):
    v = np.asarray(a, np.float32).ravel()
    lignes = [",".join(float(t).hex() for t in v[i:i + 16]) for i in range(0, v.size, 16)]
    return f"static const float {nom}[{v.size}] = {{\n" + ",\n".join(lignes) + "};\n"

def ent(nom, a, ctype):
    v = np.asarray(a).ravel()
    lignes = [",".join(str(int(t)) for t in v[i:i + 64]) for i in range(0, v.size, 64)]
    return f"static const {ctype} {nom}[{v.size}] = {{\n" + ",\n".join(lignes) + "};\n"

C6PAD = -(-NL // 64) * 64                    # multiple de TO * NB_ACC = 64
w6q = np.zeros((C6PAD, 128, 5, 5), np.int8); w6q[:NL] = WQ[2]
d = [f"/* Genere par gen_ga_locod.py depuis {os.path.normpath(EXPORT)} */\n",
     f"#define NB_LATENTS {NL}\n#define C6PAD {C6PAD}\n",
     fl("W0", W[0]), fl("B0", B[0]),
     fl("W2F", W[1]), fl("W4F", W[2]), fl("W6F", W[3]),          # flottant : mode A (= Aidge)
     fl("B2", B[1]), fl("B4", B[2]), fl("B6", B[3]),
     ent("W2Q", WQ[0], "signed char"), ent("W4Q", WQ[1], "signed char"), ent("W6Q", w6q, "signed char"),
     fl("SC2", SC[0]), fl("SC4", SC[1]), fl("SC6", SC[2]), fl("INV_S", INV_S),
     ent("W0Q16", np.concatenate([W0Q16.ravel(), np.zeros(8, np.int16)]), "short"), fl("S0C", S0C)]
for k in range(3):
    row, col, val = [0], [], []
    for c in range(128):
        nz = np.nonzero(G[k][c])[0]
        col += nz.tolist(); val += G[k][c, nz].tolist(); row.append(len(col))
    d += [ent(f"GDN_ROW{k}", row, "int"), ent(f"GDN_COL{k}", col, "unsigned short"),
          fl(f"GDN_VAL{k}", val), fl(f"GDN_BETA{k}", BETA[k])]
d += ["static const int *const GDN_ROW[3] = {GDN_ROW0, GDN_ROW1, GDN_ROW2};\n",
      "static const unsigned short *const GDN_COL[3] = {GDN_COL0, GDN_COL1, GDN_COL2};\n",
      "static const float *const GDN_VAL[3] = {GDN_VAL0, GDN_VAL1, GDN_VAL2};\n",
      "static const float *const GDN_BETA[3] = {GDN_BETA0, GDN_BETA1, GDN_BETA2};\n",
      fl("MEDIANES", med.numpy()[actifs]),
      ent("IMG_TEST", img, "unsigned char"),
      f'static const char NOM_IMG_TEST[] = "{os.path.basename(f_img)}";\n',
      fl("Y_FLOAT_REF", yf), fl("Y_INT8_REF", yq)]

coeur = open(os.path.join(ICI, "ga_locod_core.c"), encoding="utf8").read()
noyaux = open(os.path.join(EXPORT, "dnn", "src", "noyaux_ga.h"), encoding="utf8").read()
image = open(os.path.join(ICI, "lecture_image.c"), encoding="utf8").read()
for nom, txt in (("NOYAUX", noyaux), ("IMAGE", image), ("DONNEES", "".join(d))):
    coeur = coeur.replace(f"/*@@{nom}@@*/", txt)
# locod.sh repere les accelerateurs par recherche de texte : verifier qu'aucun "FPGA(" parasite
assert len(re.findall(r"FPGA\(", coeur)) == 2, "FPGA( doit apparaitre exactement 2 fois (appels du main)"
open(os.path.join(ICI, "ga_locod.c"), "w", encoding="utf8").write(coeur)
json.dump(info, open(os.path.join(ICI, "canaux_latents.json"), "w"), indent=1)
print(f"4) ga_locod.c ecrit ({os.path.getsize(os.path.join(ICI, 'ga_locod.c')) / 1e6:.1f} Mo), image de test "
      f"{os.path.basename(f_img)} ; int8/flottant sur cette image : ecart max {np.abs(yq - yf).max():.3f}")
