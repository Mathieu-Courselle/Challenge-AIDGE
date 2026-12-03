"""
Etude de quantification INT8 du codeur g_a de Balle (bmshj2018-factorized, qualite 3).

Schema retenu (le meme sera code en C) :
  - conv0 (3 -> 128) et les 3 GDN : flottant, sur le CPU
  - conv2, conv4, conv6 (128 -> 128/128/192, 5x5, pas 2) : entiers, accelerables sur FPGA
      activations : int8 symetrique, une echelle par tenseur (calibree sur DataSet/train)
      poids       : int8 symetrique, une echelle par canal de sortie
      accumulation int32, puis  z = acc * (s_act * s_w[c]) + biais[c]   en flottant

Usage : python quantif_balle.py [nb_images_calibration] [nb_images_test]
"""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import sys, glob, json
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_factorized

torch.set_grad_enabled(False)
N_CAL = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
N_TEST = int(sys.argv[2]) if len(sys.argv) > 2 else 1248
DATA = DATASET
HUGO = os.path.join(RACINE, "export_aidge/bmshj2018-factorized/export_ga_test")   # export Aidge (dossier d Hugo)

net = bmshj2018_factorized(quality=3, pretrained=True).eval()
ga = net.g_a  # conv0, gdn, conv2, gdn, conv4, gdn, conv6
convs = [ga[0], ga[2], ga[4], ga[6]]
gdns = [ga[1], ga[3], ga[5]]

# --- 1. meme modele que l'export Aidge ? ---
x_h = torch.from_numpy(np.load(f"{HUGO}/input.npy"))
ref = np.load(f"{HUGO}/reference.npy")
print("1) ecart g_a CompressAI / reference Aidge :", float(np.abs(ga(x_h).numpy() - ref).max()))

def load(files):
    return torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
                                      for f in files]).transpose(0, 3, 1, 2).copy())

train = sorted(glob.glob(f"{DATA}/train/*.png"))
test = sorted(glob.glob(f"{DATA}/test/*.png"))
rng = np.random.default_rng(0)
cal = load([train[i] for i in rng.choice(len(train), N_CAL, replace=False)])
tst = load(test[:N_TEST])

def gdn(g, z):
    gamma = g.gamma_reparam(g.gamma)[:, :, None, None]
    beta = g.beta_reparam(g.beta)
    return z / torch.sqrt(F.conv2d(z * z, gamma, beta))

# --- 2. calibration : amplitude des entrees de conv2, conv4, conv6 ---
acts = []
h = convs[0](cal)
for k in range(3):
    h = gdn(gdns[k], h)
    acts.append(h)
    h = convs[k + 1](h)
s_act = [float(np.percentile(a.abs().numpy(), 99.999)) / 127.0 for a in acts]
print("2) echelles d'activation (entrees conv2/4/6) :", [f"{s:.5f}" for s in s_act])

# --- 3. poids int8 par canal de sortie ---
qw, s_w = [], []
for c in convs[1:]:
    w = c.weight.detach()
    s = w.abs().amax(dim=(1, 2, 3)) / 127.0
    qw.append(torch.clamp(torch.round(w / s[:, None, None, None]), -127, 127))
    s_w.append(s)

def ga_quant(x):
    h = convs[0](x)
    for k in range(3):
        h = gdn(gdns[k], h)
        a = torch.clamp(torch.round(h / s_act[k]), -127, 127)
        acc = F.conv2d(a.double(), qw[k].double(), stride=2, padding=2)  # entiers exacts
        h = (acc * (s_act[k] * s_w[k].double())[None, :, None, None]).float() + convs[k + 1].bias[None, :, None, None]
    return h

# --- 4. qualite de compression : float vs int8 ---
def evaluate(enc, x):
    bpp, psnr, ys = [], [], []
    for i in range(0, len(x), 128):
        xb = x[i:i + 128]
        y = enc(xb)
        y_hat, lik = net.entropy_bottleneck(y)
        xh = net.g_s(y_hat).clamp(0, 1)
        bpp.append(-torch.log2(lik).sum(dim=(1, 2, 3)) / (64 * 64))
        psnr.append(-10 * torch.log10(((xh - xb) ** 2).mean(dim=(1, 2, 3))))
        ys.append(y)
    return torch.cat(bpp).mean().item(), torch.cat(psnr).mean().item(), torch.cat(ys)

b_f, p_f, y_f = evaluate(ga, tst)
b_q, p_q, y_q = evaluate(ga_quant, tst)
same = (torch.round(y_f) == torch.round(y_q)).float().mean().item()
print(f"4) test ({len(tst)} images 64x64)")
print(f"   float : {b_f:.3f} bpp, PSNR {p_f:.2f} dB")
print(f"   int8  : {b_q:.3f} bpp, PSNR {p_q:.2f} dB   (latents arrondis identiques : {100*same:.2f} %)")
json.dump({"s_act": s_act, "bpp_float": b_f, "psnr_float": p_f, "bpp_int8": b_q, "psnr_int8": p_q,
           "latents_identiques": same}, open("quantif_resultats.json", "w"), indent=1)
