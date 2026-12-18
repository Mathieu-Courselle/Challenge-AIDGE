import glob, json, sys, numpy as np, torch
from PIL import Image
from compressai.zoo import bmshj2018_factorized
net = bmshj2018_factorized(quality=3, pretrained=True).eval()
w = net.g_a[6].weight.detach().numpy()
l1 = np.abs(w).reshape(w.shape[0], -1).sum(1)
dead = np.where(l1 < 0.1)[0]; alive = np.where(l1 >= 0.1)[0]
med = net.entropy_bottleneck._get_medians().detach().reshape(-1).numpy()
files = sorted(glob.glob(sys.argv[1] + "/*.png"))
ys = []
with torch.no_grad():
    for i in range(0, len(files), 64):
        x = torch.stack([torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255.).permute(2, 0, 1) for f in files[i:i+64]])
        ys.append(net.g_a(x).numpy())
y = np.concatenate(ys)  # N,192,4,4
sym = np.round(y - med[None, :, None, None])
sd = sym[:, dead]
const = sd.reshape(len(dead), -1) if False else sd.transpose(1, 0, 2, 3).reshape(len(dead), -1)
uniq = [np.unique(c) for c in const]
nonconst = [int(dead[k]) for k, u in enumerate(uniq) if len(u) > 1]
print("images", len(files), "dead", len(dead), "alive", len(alive))
print("dead channels with non-constant symbol:", nonconst)
print("y range on dead channels: dev from bias max", float(np.abs(y[:, dead] - net.g_a[6].bias.detach().numpy()[dead][None, :, None, None]).max()))
print("symbol values used:", sorted({float(v) for u in uniq for v in u}))
# constant y value giving the same dequantized latent: med + symbol
cst = (med[dead] + np.array([u[0] for u in uniq])).astype(np.float32)
json.dump({"dead": dead.tolist(), "alive": alive.tolist(), "const_y": cst.tolist(), "medians": med.tolist(),
           "nonconst": nonconst}, open(sys.argv[2], "w"))
