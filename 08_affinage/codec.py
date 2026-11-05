"""Encode / decode une image avec bmshj2018_factorized q3 (modele d'origine ou affine).
  python3 codec.py encode image.png image.bin [finetuned_q3.pth]   (affiche aussi le PSNR apres decodage)
  python3 codec.py decode image.bin image_decodee.png [finetuned_q3.pth]
Le fichier .bin contient : largeur et hauteur (2 x 2 octets), puis le flux compresse (rANS)."""
import sys, struct, os, math
import torch, torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import compressai.zoo as zoo

mode, entree, sortie = sys.argv[1:4]
poids = sys.argv[4] if len(sys.argv) > 4 else None
net = zoo.bmshj2018_factorized(quality=3, pretrained=True).eval()
if poids:
    sd = torch.load(poids, map_location="cpu")
    eb = net.entropy_bottleneck
    for nom in ("_quantized_cdf", "_offset", "_cdf_length"):     # tables de probabilites : taille differente apres entrainement
        getattr(eb, nom).resize_(sd["entropy_bottleneck." + nom].shape)
    net.load_state_dict(sd)
net.update(force=True)


def pad(x):
    h, w = x.shape[2:]
    H, W = (h + 63) // 64 * 64, (w + 63) // 64 * 64
    return F.pad(x, (0, W - w, 0, H - h), mode="replicate"), h, w


def decode(flux, w, h):
    H, W = (h + 63) // 64 * 64, (w + 63) // 64 * 64
    with torch.no_grad():
        return net.decompress([[flux]], [H // 16, W // 16])["x_hat"].clamp(0, 1)[:, :, :h, :w]


if mode == "encode":
    x = transforms.ToTensor()(Image.open(entree).convert("RGB")).unsqueeze(0)
    xp, h, w = pad(x)
    with torch.no_grad():
        flux = net.compress(xp)["strings"][0][0]
    with open(sortie, "wb") as f:
        f.write(struct.pack("<HH", w, h) + flux)
    mse = torch.mean((decode(flux, w, h) - x) ** 2).item()
    print("%s : %dx%d -> %s (%d octets, %.3f bpp, PSNR %.2f dB)" % (
        os.path.basename(entree), w, h, sortie, len(flux) + 4, 8 * (len(flux) + 4) / (w * h),
        99.0 if mse == 0 else 10 * math.log10(1.0 / mse)))
else:
    d = open(entree, "rb").read()
    w, h = struct.unpack("<HH", d[:4])
    transforms.ToPILImage()(decode(d[4:], w, h)[0]).save(sortie)
    print(entree, "->", sortie, "(%dx%d)" % (w, h))
