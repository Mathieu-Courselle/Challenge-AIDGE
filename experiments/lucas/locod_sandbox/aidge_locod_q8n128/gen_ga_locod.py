"""
Genere ga_locod.c (fichier UNIQUE, compatible locod.sh) pour le codeur q8 ELAGUE A 128 CANAUX
(bmshj2018-factorized qualite 8, codeur g_a reduit de 192 a 128 canaux caches puis affine :
export_aidge/bmshj2018-factorized-q8/elaguer_q8_128.py et affiner_q8.py --n128), a partir de :
  - l'export Aidge / Acetone : export_aidge/bmshj2018-factorized-q8/export_ga_acetone_optim_q8n128 ;
  - ga_locod_core.c : COPIE du programme q3 (../aidge_locod_optim, non modifie), meme accelerateur v2
    (2 x 64 canaux de conv2) : le circuit build/aidge_locod_v2/fpga.bin sert tel quel ;
  - lecture_image.c.
N = 128 canaux (comme la q3), 320 latents dont NB_LATENTS actifs.
Usage : python3 gen_ga_locod.py --ckpt affine_q8n128.pth.tar [--rapide] [indice_image_test] [nb_images_test]

Etapes :
  1. relit les poids de l'export et verifie qu'un modele PyTorch equivalent redonne la sortie de
     reference de l'export (data/entree_ref.bin -> data/sortie_ref.bin) ;
  2. quantification int8 de conv2/4/6 :
     activations int8 avec une echelle PAR CANAL s_a[c] (centile 99,99 sur 1000 images de
     DataSet/train, graine 0), compensee dans les poids : w' = w * s_a[c] ; poids int8 avec une
     echelle par canal de sortie ; accumulation int32 ; z = acc * s_w[o] + biais[o] ;
     conv0 en entiers (pixels 0..255 x poids int16) ;
  3. qualite de compression sur DataSet/test (modele d'entropie et decodeur g_s du MEME modele) :
     g_a d'origine, g_a optimise flottant, g_a optimise int8. Metriques du concours : PSNR, SSIM
     (fenetre uniforme 7x7 comme skimage, et gaussienne 11x11), PSNR x SSIM, taux de compression
     (octets reellement produits par le codeur entropique de CompressAI / 12 288 octets de l'image) ;
  4. ecrit ga_locod.c (+ une image de test et les sorties attendues), quantif_resultats.json et
     canaux_latents.json.

Usage (dans Ubuntu) :
  . ~/aidge_project/venv_compressai/bin/activate
  python3 gen_ga_locod.py [--ckpt affine_q8.pth.tar] [--sans-fpga] [--rapide] [indice_image_test] [nb_images_test]
  --ckpt : modele affine (affiner_q8.py) ; il doit etre celui qui a servi a l'export Aidge.
  --sans-fpga : programme CPU seul (ecrit dans cpu/) ; --rapide : sans l'evaluation sur 1 248 images.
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
from pytorch_msssim import ssim as ssim_gauss

ICI = os.path.dirname(os.path.abspath(__file__))
EXPORT_Q8 = os.path.normpath(os.path.join(ICI, "..", "..", "export_aidge", "bmshj2018-factorized-q8"))
if not os.path.isdir(EXPORT_Q8):
    EXPORT_Q8 = os.path.join(RACINE, "export_aidge/bmshj2018-factorized-q8")
sys.path.insert(0, EXPORT_Q8)
import modele_q8                              # noqa: E402  (poids d'origine ou modele affine)

torch.set_grad_enabled(False)
CKPT = modele_q8.ckpt_demande()
if CKPT and not os.path.isabs(CKPT) and not os.path.exists(CKPT):
    CKPT = os.path.join(EXPORT_Q8, CKPT)
args = sys.argv[1:]
SANS_FPGA = "--sans-fpga" in args            # programme CPU seul (config B), sans LoCod
ACC128 = "--acc128" in args                  # variante a UN accelerateur de 128 canaux (-> acc128/)
if ACC128:
    args.remove("--acc128")
if SANS_FPGA:
    args.remove("--sans-fpga")
RAPIDE = "--rapide" in args                  # sans l'evaluation de qualite (mise au point du C)
if RAPIDE:
    args.remove("--rapide")
QUALITE = 8
IDX = int(args[0]) if len(args) > 0 else 0
N_TEST = int(args[1]) if len(args) > 1 else 1248
N_CAL = 1000
CENTILE = 99.99

SORTIE = os.path.join(ICI, "cpu") if SANS_FPGA else (os.path.join(ICI, "acc128") if ACC128 else ICI)
os.makedirs(SORTIE, exist_ok=True)
EXPORT = os.path.join(EXPORT_Q8, "export_ga_acetone_optim_q8n128")
DATA = DATASET
# ---------------------------------------------------------------- 1. poids de l'export
def lire_param(nom):
    txt = open(os.path.join(EXPORT, "dnn", "include", "parameters", nom + ".h"), encoding="utf8").read()
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    corps = txt[txt.index("{") + 1: txt.rindex("}")]
    return np.array([float.fromhex(v) for v in re.findall(r"-?0x[0-9a-fA-F.]+p[+-]?\d+", corps)], np.float32)

info = json.load(open(os.path.join(EXPORT, "canaux_latents.json")))
actifs = info["canaux_actifs"]
NL = len(actifs)
B = [lire_param(f"data_{k}_bias") for k in (0, 2, 4, 6)]
N = B[0].size                                             # canaux de conv0/2/4 et des GDN
W = [lire_param(f"data_{k}_weight").reshape(-1, 3 if k == 0 else N, 5, 5) for k in (0, 2, 4, 6)]
G = [lire_param(f"data_{k}_gamma").reshape(N, N) for k in (1, 3, 5)]
BETA = [lire_param(f"data_{k}_beta") for k in (1, 3, 5)]
assert W[3].shape[0] == NL and all(w.shape[0] == N for w in W[:3])
assert N == 128, "codeur q8 elague : N = 128 (programme et circuit v2 de la q3)"
AVEC_FPGA = 3 if ACC128 else 2               # v2 de la q3 (2 x 64 canaux) ou 1 accelerateur 128 canaux
NB_ACC = 1 if ACC128 else 2
Wt = [torch.from_numpy(w) for w in W]; Bt = [torch.from_numpy(b) for b in B]
Gt = [torch.from_numpy(g) for g in G]; BETAt = [torch.from_numpy(b) for b in BETA]
print(f"export : {os.path.normpath(EXPORT)} | modele : {CKPT or 'CompressAI origine'} | N = {N} canaux | "
      f"{NL} latents actifs sur {info['nb_canaux_total']} | gamma non nuls : {[int((g != 0).sum()) for g in G]}"
      f" | FPGA : {f'accelerateur v{AVEC_FPGA}' if AVEC_FPGA else 'non (CPU seul)'}")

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
S_ACT = []
h = F.conv2d(cal, Wt[0], Bt[0], stride=2, padding=2)
del cal
for k in range(3):
    h = gdn(h, k)
    a = h.abs().permute(1, 0, 2, 3).reshape(N, -1).numpy()
    S_ACT.append(np.maximum(np.percentile(a, CENTILE, axis=1) / 127.0, 1e-8))
    del a
    h = F.conv2d(h, Wt[k + 1], Bt[k + 1], stride=2, padding=2) if k < 2 else None
S_ACT = np.stack(S_ACT).astype(np.float32)                         # [3][N]
INV_S = (np.float32(1.0) / S_ACT).astype(np.float32)   # le C multiplie par l'inverse (pas de division)
print(f"2) echelles d'activation par canal (centile {CENTILE}, {N_CAL} images d'apprentissage) : min / max par couche",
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
s0w = (np.abs(W[0]).reshape(N, -1).max(1) / 32767.0).astype(np.float32)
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
net = modele_q8.charger(CKPT)                     # meme modele que l'export (origine ou affine)

med = net.entropy_bottleneck._get_medians().reshape(-1)

def vers_m(y_act):                                     # latents actifs -> M canaux (mediane ailleurs)
    y = med.reshape(1, -1, 1, 1).repeat(y_act.shape[0], 1, 4, 4).clone()
    y[:, actifs] = y_act
    return y

def ssim_uniforme(x, y):
    """SSIM de skimage par defaut (fenetre uniforme 7x7, covariance d'echantillon, data_range 1),
    moyenne sur les 3 canaux ; les pixels a moins de 3 du bord sont exclus, comme skimage."""
    x, y = x.double(), y.double()
    f = lambda t: F.avg_pool2d(t, 7, stride=1)
    ux, uy = f(x), f(y)
    cn = 49.0 / 48.0
    vx = cn * (f(x * x) - ux * ux); vy = cn * (f(y * y) - uy * uy); vxy = cn * (f(x * y) - ux * uy)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    return s.mean(dim=(1, 2, 3)).float()

def evaluer(enc, x):
    r = {k: [] for k in ("bpp", "psnr", "ssim", "ssim_g", "octets", "sym")}
    for i in range(0, len(x), 128):
        xb = x[i:i + 128]
        y = enc(xb)
        y_hat, lik = net.entropy_bottleneck(y)       # y_hat = round(y - mediane) + mediane
        xh = net.g_s(y_hat).clamp(0, 1)
        r["bpp"].append(-torch.log2(lik).sum(dim=(1, 2, 3)) / (64 * 64))
        r["psnr"].append(-10 * torch.log10(((xh - xb) ** 2).mean(dim=(1, 2, 3))))
        r["ssim"].append(ssim_uniforme(xh, xb))
        r["ssim_g"].append(ssim_gauss(xh, xb, data_range=1.0, size_average=False))
        r["octets"].append(torch.tensor([float(len(s)) for s in net.entropy_bottleneck.compress(y)]))
        r["sym"].append(torch.round(y - med.reshape(1, -1, 1, 1)))
    r = {k: torch.cat(v) for k, v in r.items()}
    m = {k: r[k].mean().item() for k in ("bpp", "psnr", "ssim", "ssim_g", "octets")}
    m["psnr_x_ssim"] = m["psnr"] * m["ssim"]
    m["psnr_x_ssim_gauss"] = m["psnr"] * m["ssim_g"]
    m["taux_compression_pct"] = 100.0 * m["octets"] / (64 * 64 * 3)
    return m, r["sym"]

tst = charger(test[:8 if RAPIDE else N_TEST])
r_o, s_o = evaluer(net.g_a, tst)
r_f, s_f = evaluer(lambda x: vers_m(ga_float(x)), tst)
r_q, s_q = evaluer(lambda x: vers_m(ga_int8(x)), tst)
n = s_o.numel()
r_f["symboles_differents"] = int((s_f != s_o).sum()); r_q["symboles_differents"] = int((s_q != s_o).sum())
print(f"3) qualite sur {len(tst)} images de test 64x64 (taux = octets du codeur entropique / 12 288) :")
for nom, r in (("g_a d'origine (CompressAI)", r_o), ("optimise Aidge, flottant", r_f), ("optimise Aidge, int8", r_q)):
    print(f"   {nom:27s}: {r['bpp']:.4f} bpp | taux {r['taux_compression_pct']:.2f} % | PSNR {r['psnr']:.3f} dB"
          f" | SSIM {r['ssim']:.4f} (gauss. {r['ssim_g']:.4f}) | PSNR x SSIM {r['psnr_x_ssim']:.2f}"
          f" (gauss. {r['psnr_x_ssim_gauss']:.2f})"
          + (f" | symboles differents de l'origine : {r['symboles_differents']} / {n}" if "symboles_differents" in r else ""))
if not RAPIDE:
  json.dump({"qualite": QUALITE, "modele": CKPT or "origine", "N": N, "latents_actifs": NL, "centile": CENTILE, "images_calibration": N_CAL,
           "s_act": S_ACT.tolist(), "images_test": len(tst),
           "origine": r_o, "flottant": r_f, "int8": r_q, "symboles_total": n},
          open(os.path.join(SORTIE, "quantif_resultats.json"), "w"), indent=1)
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

C6PAD = -(-NL // 16) * 16                    # multiple de TO = 16 (tuiles CPU de conv6)
w6q = np.zeros((C6PAD, N, 5, 5), np.int8); w6q[:NL] = WQ[2]
config = (f"#define QUALITE   {QUALITE}      /* bmshj2018-factorized, qualite CompressAI */\n"
          f"#define CIN       {N}    /* N : canaux de conv0/2/4 et des GDN */\n"
          f"#define AVEC_FPGA {AVEC_FPGA}      /* 0 : CPU seul ; 2 : accelerateur v2 (N = 128) ; 3 : v3 (N = 192) */\n")
# appels LoCod : init_locod(N) et un FPGA(...) par accelerateur, ecrits en dur (regles de locod.sh)
appels = (f'    if (init_locod({NB_ACC}) != 0) {{ printf("echec de l\'initialisation LoCod\\n"); return 1; }}\n'
          "    t = now_s();\n" + "".join(f"    FPGA(conv2_fpga_{a}, &P[{a}], &R[{a}], {a});\n" for a in range(NB_ACC)))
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
    for c in range(N):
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

coeur = open(os.path.join(ICI, "ga_locod_core_acc128.c" if ACC128 else "ga_locod_core.c"), encoding="utf8").read()
noyaux = open(os.path.join(EXPORT, "dnn", "src", "noyaux_ga.h"), encoding="utf8").read()
image = open(os.path.join(ICI, "lecture_image.c"), encoding="utf8").read()
remplacements = [("NOYAUX", noyaux), ("IMAGE", image), ("DONNEES", "".join(d))]
if ACC128:
    remplacements += [("CONFIG", config), ("APPELS_FPGA", appels)]
for nom, txt in remplacements:
    assert coeur.count(f"/*@@{nom}@@*/") == 1, nom
    coeur = coeur.replace(f"/*@@{nom}@@*/", txt)
# locod.sh repere les accelerateurs par recherche de texte : verifier qu'aucun "FPGA(" parasite
assert len(re.findall(r"FPGA\(", coeur)) == NB_ACC, f"FPGA( doit apparaitre exactement {NB_ACC} fois"
open(os.path.join(SORTIE, "ga_locod.c"), "w", encoding="utf8").write(coeur)
json.dump(info, open(os.path.join(SORTIE, "canaux_latents.json"), "w"), indent=1)
print(f"4) {os.path.join(SORTIE, 'ga_locod.c')} ecrit ({os.path.getsize(os.path.join(SORTIE, 'ga_locod.c')) / 1e6:.1f} Mo),"
      f" image de test {os.path.basename(f_img)} ; int8/flottant sur cette image : ecart max {np.abs(yq - yf).max():.3f}")
