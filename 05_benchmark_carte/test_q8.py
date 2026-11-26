"""Verifie balle.c (mode int8 par canal, qualite 8 : N=192, M=320) contre une reference numpy, sans PyTorch.
Modele aleatoire ; la reference applique EXACTEMENT les formules du fichier QI8B (conv0 flottante, couches 1-3 int8 par canal,
GDN et decodeur flottants). Usage :  python3 test_q8.py ./balle_x86 [N=192] [M=320]"""
import sys, subprocess, numpy as np
from balle_format import write_weights, quantifie_par_canal, write_int8_pc

N = int(sys.argv[2]) if len(sys.argv) > 2 else 192
M = int(sys.argv[3]) if len(sys.argv) > 3 else 320
rng = np.random.default_rng(7); L = 24
def conv_w(co, ci): return (rng.standard_normal((co, ci, 5, 5)) * np.sqrt(2.0 / (ci * 25))).astype(np.float32)
def deconv_w(ci, co): return (rng.standard_normal((ci, co, 5, 5)) * np.sqrt(2.0 / (ci * 25 / 4))).astype(np.float32)
def bias(c): return (rng.standard_normal(c) * 0.05).astype(np.float32)
def gdn_p(C): return ((np.abs(rng.standard_normal((C, C))) * 0.02 * 128 / C).astype(np.float32), (1 + rng.random(C)).astype(np.float32))
convs_a = [(conv_w(N, 3), bias(N)), (conv_w(N, N), bias(N)), (conv_w(N, N), bias(N)), (conv_w(M, N) * 12, bias(M))]
gdns_a = [gdn_p(N) for _ in range(3)]
convs_s = [(deconv_w(M, N), bias(N)), (deconv_w(N, N), bias(N)), (deconv_w(N, N), bias(N)), (deconv_w(N, 3), bias(3))]
gdns_s = [gdn_p(N) for _ in range(3)]
medians = (rng.standard_normal(M) * 0.3).astype(np.float32)
cdf_len = np.array([14 + (c % 6) for c in range(M)], dtype=np.int32)
offsets = np.array([-((int(cdf_len[c]) - 2) // 2) for c in range(M)], dtype=np.int32)
cdf = np.zeros((M, L), dtype=np.int32)
for c in range(M):
    ns = int(cdf_len[c]) - 1
    p = rng.random(ns) + 0.2; p[-1] = 0.01
    f = np.floor(p / p.sum() * (65536 - ns)).astype(np.int64) + 1
    f[np.argmax(f)] += 65536 - f.sum()
    cdf[c, :ns + 1] = np.concatenate([[0], np.cumsum(f)])

def conv(x, w, b):
    co, ci = w.shape[:2]; H, W = x.shape[1:]; oh, ow = H // 2, W // 2
    xp = np.pad(x, ((0, 0), (2, 2), (2, 2))); out = np.zeros((co, oh, ow), np.float64)
    for ky in range(5):
        for kx in range(5):
            out += np.einsum("oc,cyx->oyx", w[:, :, ky, kx].astype(np.float64), xp[:, ky:ky + 2 * oh:2, kx:kx + 2 * ow:2].astype(np.float64))
    return out + b[:, None, None]
def deconv(x, w, b):
    ci, co = w.shape[:2]; H, W = x.shape[1:]
    full = np.zeros((co, 2 * H + 4, 2 * W + 4), np.float64)
    for ky in range(5):
        for kx in range(5):
            full[:, ky:ky + 2 * H:2, kx:kx + 2 * W:2] += np.einsum("ic,iyx->cyx", w[:, :, ky, kx].astype(np.float64), x)
    return full[:, 2:2 + 2 * H, 2:2 + 2 * W] + b[:, None, None]
def gdn(x, gamma, beta, inverse):
    n = np.sqrt(np.einsum("ij,jyx->iyx", gamma.astype(np.float64), x * x) + beta[:, None, None])
    return x * n if inverse else x / n

n = 3
yy, xx = np.mgrid[0:64, 0:64]
imgs = np.stack([np.clip(np.stack([128 + 100 * np.sin((yy + k * 9) / 7.0 + c) * np.cos(xx / (5.0 + k)) for c in range(3)], -1)
                         + rng.normal(0, 6, (64, 64, 3)), 0, 255).astype(np.uint8) for k in range(n)])

# calibration : p99,99 par canal d'entree des couches 1 a 3 (sur les 3 images, flottant), divise par 127
acts = [[], [], []]
for im in imgs:
    x = (im.astype(np.float32) / 255).transpose(2, 0, 1)
    for i in range(3):
        x = gdn(conv(x, *convs_a[i]), *gdns_a[i], False)
        if i < 3: acts[i].append(np.abs(x).reshape(N, -1))
sa = [np.maximum(np.percentile(np.concatenate(a, 1), 99.99, axis=1), 1e-3) / 127 for a in acts]
couches = [quantifie_par_canal(convs_a[i + 1][0], sa[i]) for i in range(3)]
# NB : acts[i] est l'entree de la couche i+1 (sortie du GDN i)
write_int8_pc("i8_test.bin", couches)

def reference(img):
    x = (img.astype(np.float32) / 255).transpose(2, 0, 1)
    x = gdn(conv(x, *convs_a[0]), *gdns_a[0], False)
    for i in range(3):
        wq, sc, invc = couches[i]
        xq = np.clip(np.rint(x.astype(np.float32) * invc[:, None, None]), -127, 127)       # produit en float32 comme balle.c
        acc = conv(xq, wq.astype(np.float64), np.zeros(wq.shape[0]))                         # somme entiere : exacte
        y = (acc.astype(np.float32) * sc[:, None, None] + convs_a[i + 1][1][:, None, None]).astype(np.float64)
        x = gdn(y, *gdns_a[i + 1], False) if i < 2 else y
    sym = np.rint(x - medians[:, None, None]).astype(np.int32)
    z = sym.astype(np.float64) + medians[:, None, None]
    for i in range(3): z = gdn(deconv(z, *convs_s[i]), *gdns_s[i], True)
    return sym, np.clip(deconv(z, *convs_s[3]), 0, 1)

sym0, xh0 = reference(imgs[0])
write_weights("w_test.bin", convs_a, gdns_a, convs_s, gdns_s, medians, offsets, cdf_len, cdf)
imgs.tofile("img_test.bin")
with open("chk_test.bin", "wb") as f:
    f.write(sym0.astype("<i4").tobytes()); f.write(xh0.transpose(1, 2, 0).astype("<f4").tobytes())
print("N=%d M=%d | symboles : min %d max %d | non nuls %.1f %%" % (N, M, sym0.min(), sym0.max(), 100 * (sym0 != 0).mean()))
for env in ({}, {"BALLE_THREADS": "2"}, {"BALLE_KERNEL": "s16"}):
    import os
    r = subprocess.run([sys.argv[1], "w_test.bin", "img_test.bin", str(n), "out_test.csv", "chk_test.bin"], capture_output=True, text=True,
                       env={**os.environ, "BALLE_INT8": "i8_test.bin", **env})
    print(env or "defaut", "->", [l for l in r.stdout.splitlines() if "VERIF" in l or "aller-retour" in l.lower() or "RESULTATS" in l][:3], r.stderr[:200])
