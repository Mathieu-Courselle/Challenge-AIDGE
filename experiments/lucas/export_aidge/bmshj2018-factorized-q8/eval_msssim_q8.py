"""Compare, sur DataSet/test, bmshj2018-factorized q7/q8 entraines en MSE et en MS-SSIM (CompressAI) :
bpp, taux reel, PSNR, SSIM (uniforme 7x7) et PSNR x SSIM. Mesure aussi la vitesse d'un pas
d'entrainement (lot de 16, 64x64) sur ce PC."""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import glob, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_factorized

DATA = DATASET
test = sorted(glob.glob(f"{DATA}/test/*.png"))
X = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
                               for f in test]).transpose(0, 3, 1, 2).copy())

def ssim_unif(x, y):
    x, y = x.double(), y.double()
    f = lambda t: F.avg_pool2d(t, 7, stride=1)
    ux, uy = f(x), f(y); cn = 49.0 / 48.0
    vx = cn * (f(x * x) - ux * ux); vy = cn * (f(y * y) - uy * uy); vxy = cn * (f(x * y) - ux * uy)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))).mean(dim=(1, 2, 3))

with torch.no_grad():
    for metric in ("mse", "ms-ssim"):
        for q in (7, 8):
            net = bmshj2018_factorized(quality=q, metric=metric, pretrained=True).eval(); net.update()
            P, S, R, O = [], [], [], []
            for i in range(0, len(X), 128):
                x = X[i:i + 128]; o = net(x); xh = o["x_hat"].clamp(0, 1)
                P.append(-10 * torch.log10(((xh - x) ** 2).mean(dim=(1, 2, 3)))); S.append(ssim_unif(xh, x))
                R.append(sum(-torch.log2(l).sum(dim=(1, 2, 3)) for l in o["likelihoods"].values()) / 4096)
                O.append(torch.tensor([float(len(s)) for s in net.compress(x)["strings"][0]]))
            p, s = torch.cat(P).mean().item(), torch.cat(S).mean().item()
            print(f"{metric:8s} q{q} : {torch.cat(R).mean():.3f} bpp | taux {100 * torch.cat(O).mean() / 12288:.2f} % | "
                  f"PSNR {p:.3f} | SSIM {s:.4f} | PxS {p * s:.2f}", flush=True)

net = bmshj2018_factorized(quality=8, pretrained=True).train()
opt = torch.optim.Adam(net.parameters(), 1e-5)
x = X[:16]
for i in range(4):
    t = time.time(); o = net(x)
    loss = ((o["x_hat"] - x) ** 2).mean() + sum(torch.log(l).sum() for l in o["likelihoods"].values()) * 0
    opt.zero_grad(); loss.backward(); opt.step()
    print(f"pas d'entrainement (lot 16) : {time.time() - t:.3f} s ({torch.get_num_threads()} fils)")
