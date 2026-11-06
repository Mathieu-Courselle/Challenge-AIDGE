"""Teste le noyau int8 de balle.c (BALLE_INT8) contre une reference numpy de la "fausse quantification" du QAT
(modele aleatoire, memes formules que affiner_qat.py). Usage : python test_balle_int8.py ./balle_x86 [fils]"""
import sys, subprocess, os, numpy as np
from balle_format import write_weights, write_int8

rng = np.random.default_rng(1)
N, M, L = 128, 192, 24
exec(open("test_balle_c.py").read().split("# ---- reference numpy")[0].split("rng = np.random.default_rng(1)")[1].split("N, M, L = 128, 192, 24")[1])

def conv(x, w, b):
    co, ci = w.shape[:2]; H, W = x.shape[1:]; oh, ow = H // 2, W // 2
    xp = np.pad(x, ((0, 0), (2, 2), (2, 2))); out = np.zeros((co, oh, ow))
    for ky in range(5):
        for kx in range(5):
            out += np.einsum("oc,cyx->oyx", w[:, :, ky, kx], xp[:, ky:ky + 2 * oh:2, kx:kx + 2 * ow:2])
    return out + b[:, None, None]
def deconv(x, w, b):
    ci, co = w.shape[:2]; H, W = x.shape[1:]
    full = np.zeros((co, 2 * H + 4, 2 * W + 4))
    for ky in range(5):
        for kx in range(5):
            full[:, ky:ky + 2 * H:2, kx:kx + 2 * W:2] += np.einsum("ic,iyx->cyx", w[:, :, ky, kx], x)
    return full[:, 2:2 + 2 * H, 2:2 + 2 * W] + b[:, None, None]
def gdn(x, gamma, beta, inverse):
    n = np.sqrt(np.einsum("ij,jyx->iyx", gamma, x * x) + beta[:, None, None])
    return x * n if inverse else x / n

n = 3
yy, xx = np.mgrid[0:64, 0:64]
imgs = np.stack([np.clip(np.stack([128 + 100 * np.sin((yy + k * 9) / 7.0 + c) * np.cos(xx / (5.0 + k)) for c in range(3)], -1)
                         + rng.normal(0, 6, (64, 64, 3)), 0, 255).astype(np.uint8) for k in range(n)])
allc = [(c, False) for c in convs_a] + [(c, True) for c in convs_s]

def forward(img, quant, amax=None, record=None):
    """quant : None = flottant ; sinon liste des amax. record : liste ou l'on range les entrees de chaque conv."""
    layer = [0]
    def qin(x):
        k = layer[0]; layer[0] += 1
        if record is not None: record.append(np.abs(x).ravel())
        if quant is None: return x, None
        sx = np.float32(quant[k]) / np.float32(127.0)
        return np.clip(np.rint(x / sx), -127, 127) * sx, sx
    def qw(w, transposed):
        if quant is None: return w
        axes = (0, 2, 3) if transposed else (1, 2, 3)
        sw = np.abs(w).max(axis=axes, keepdims=True) / 127.0
        return np.clip(np.rint(w / sw), -127, 127) * sw
    x = (img.astype(np.float64) / 255).transpose(2, 0, 1)
    for i in range(3):
        xi, _ = qin(x); x = gdn(conv(xi, qw(convs_a[i][0], False), convs_a[i][1]), *gdns_a[i], False)
    xi, _ = qin(x); y = conv(xi, qw(convs_a[3][0], False), convs_a[3][1])
    sym = np.rint(y - medians[:, None, None]).astype(np.int32)
    z = sym.astype(np.float64) + medians[:, None, None]
    for i in range(3):
        zi, _ = qin(z); z = gdn(deconv(zi, qw(convs_s[i][0], True), convs_s[i][1]), *gdns_s[i], True)
    zi, _ = qin(z); xh = np.clip(deconv(zi, qw(convs_s[3][0], True), convs_s[3][1]), 0, 1)
    return sym, xh

rec = []
forward(imgs[0], None, record=rec)
amax = [float(np.percentile(r, 99.99)) for r in rec]              # calibration (image 0)
sym0, xh0 = forward(imgs[0], amax)
sym_f, _ = forward(imgs[0], None)
print("reference numpy int8 : symboles differents du flottant :", int((sym0 != sym_f).sum()), "/", sym0.size)

layers = []
for (w, b), tr in allc:
    axes = (0, 2, 3) if tr else (1, 2, 3)
    sw = np.abs(w).max(axis=axes) / 127.0
    swb = sw[None, :, None, None] if tr else sw[:, None, None, None]
    wq = np.clip(np.rint(w / swb), -127, 127).astype(np.int8)
    layers.append(dict(wq=wq, sw=sw, amax=amax[len(layers)], transposed=tr))
write_weights("w_test.bin", convs_a, gdns_a, convs_s, gdns_s, medians, offsets, cdf_len, cdf)
write_int8("int8_test.bin", layers)
imgs.tofile("img_test.bin")
with open("chk_test.bin", "wb") as f:
    f.write(sym0.astype("<i4").tobytes()); f.write(xh0.transpose(1, 2, 0).astype("<f4").tobytes())
env = dict(os.environ, BALLE_INT8="int8_test.bin", BALLE_THREADS=sys.argv[2] if len(sys.argv) > 2 else "1")
r = subprocess.run([sys.argv[1], "w_test.bin", "img_test.bin", str(n), "out_test.csv", "chk_test.bin", "recon_test.bin"], capture_output=True, text=True, env=env)
print(r.stdout, r.stderr)
rc = np.fromfile("recon_test.bin", dtype=np.uint8)[:12288].reshape(64, 64, 3) / 255.0
d = np.abs(rc - xh0.transpose(1, 2, 0))
print("image 0 reconstruite : ecart moyen %.2e | pixels a plus de 0.02 : %.3f %% | max %.2f" % (d.mean(), (d > 0.02).mean() * 100, d.max()))
print("(le modele aleatoire de ce test amplifie fortement les arrondis : quelques pixels isoles peuvent differer ; ce qui compte : 0 symbole different et un ecart moyen de l'ordre de 1e-4)")
