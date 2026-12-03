"""
Genere balle_locod.c (fichier UNIQUE, compatible locod.sh) = balle_core.c + donnees :
poids conv0/GDN (flottants), poids conv2/4/6 quantifies int8, echelles, une image de test
et la sortie attendue (calculee ici avec exactement le meme schema de quantification).

Prerequis : quantif_balle.py deja lance (fournit quantif_resultats.json).
Usage     : python gen_balle_locod.py [indice_image_test]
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
IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 0
DATA = DATASET

net = bmshj2018_factorized(quality=3, pretrained=True).eval()
ga = net.g_a
convs, gdns = [ga[0], ga[2], ga[4], ga[6]], [ga[1], ga[3], ga[5]]
s_act = [np.float32(s) for s in json.load(open("quantif_resultats.json"))["s_act"]]

f_img = sorted(glob.glob(f"{DATA}/test/*.png"))[IDX]
img = np.asarray(Image.open(f_img).convert("RGB"), np.uint8).transpose(2, 0, 1).copy()  # [3][64][64]

def gdn_params(g):
    return g.gamma_reparam(g.gamma).float(), g.beta_reparam(g.beta).float()

# poids int8 par canal de sortie + echelle combinee sc[c] = s_act * s_w[c] (float32)
wq, sc = [], []
for k, c in enumerate(convs[1:]):
    w = c.weight.detach().float()
    s_w = (w.abs().amax(dim=(1, 2, 3)) / 127.0)
    wq.append(torch.clamp(torch.round(w / s_w[:, None, None, None]), -127, 127).to(torch.int8))
    sc.append((torch.tensor(s_act[k]) * s_w).float())

# sortie attendue, meme schema que le C
x = torch.from_numpy(img).float()[None] / 255.0
h = convs[0](x)
for k in range(3):
    g, b = gdn_params(gdns[k])
    h = h / torch.sqrt(F.conv2d(h * h, g[:, :, None, None], b))
    a = torch.clamp(torch.round(h / torch.tensor(s_act[k])), -127, 127)
    acc = F.conv2d(a.double(), wq[k].double(), stride=2, padding=2).float()   # entiers exacts
    h = acc * sc[k][None, :, None, None] + convs[k + 1].bias.float()[None, :, None, None]
y_ref = h[0].numpy().ravel()
y_float = ga(x)[0].numpy().ravel()
print(f"image {f_img.split('/')[-1]} | ecart int8/float sur y : {np.abs(y_ref - y_float).max():.3f}"
      f" | latents identiques : {100 * np.mean(np.round(y_ref) == np.round(y_float)):.1f} %")

def fl(name, arr):
    v = np.asarray(arr, np.float32).ravel()
    body = ",".join(float(t).hex() for t in v)
    return f"static const float {name}[{v.size}] = {{{body}}};\n"

def i8(name, arr):
    v = np.asarray(arr, np.int8).ravel()
    lines = [",".join(str(int(t)) for t in v[i:i + 64]) for i in range(0, v.size, 64)]
    return f"static const signed char {name}[{v.size}] = {{\n" + ",\n".join(lines) + "};\n"

def ints(name, arr, ctype):
    v = np.asarray(arr).ravel()
    return f"static const {ctype} {name}[{v.size}] = {{{','.join(str(int(t)) for t in v)}}};\n"

d = [f"/* --- Donnees generees par gen_balle_locod.py (image de test : {f_img.split('/')[-1]}) --- */\n"]
d.append(ints("IMG", img, "unsigned char"))
d.append(fl("W0", convs[0].weight)); d.append(fl("B0", convs[0].bias))
for k, n in zip(range(3), ("1", "3", "5")):
    g, b = gdn_params(gdns[k])
    d.append(fl("GAMMA" + n, g)); d.append(fl("BETA" + n, b))
for k, n in zip(range(3), ("2", "4", "6")):
    d.append(i8(f"W{n}Q", wq[k])); d.append(fl(f"SC{n}", sc[k])); d.append(fl(f"B{n}", convs[k + 1].bias))
d.append(fl("S_ACT", s_act))
d.append(fl("Y_REF", y_ref))
d.append(ints("Y_HAT_REF", np.round(y_ref).astype(int), "int"))

core = open("balle_core.c").read()
open("balle_locod.c", "w").write(core.replace("/*@@DONNEES@@*/", "".join(d)))
print("balle_locod.c ecrit")
