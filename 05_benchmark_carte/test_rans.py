"""Test de rans_enc : tables synthetiques (CDF laplaciennes avec echappement), latents aleatoires avec valeurs aberrantes,
aller-retour enc -> dec, comparaison avec les symboles attendus round(y - mediane). Usage : python3 test_rans.py [rans_enc]"""
import sys, subprocess, os, tempfile
import numpy as np
import balle_format as bf, export_tables as et

exe = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "./rans_enc")
rng = np.random.default_rng(3)
N_, M, L, n, NI = (8, 320, 120, 275, 200) if os.environ.get("GRAND") else (8, 40, 60, 31, 50)
tmp = tempfile.mkdtemp()
def conv(ci, co): return (rng.normal(size=(co, ci, 5, 5)).astype("f4"), np.zeros(co, "f4"))
def deconv(ci, co): return (rng.normal(size=(ci, co, 5, 5)).astype("f4"), np.zeros(co, "f4"))
def gdn(c): return (np.eye(c, dtype="f4"), np.ones(c, "f4"))
med = rng.uniform(-1.5, 1.5, M).astype("f4")
cl = np.zeros(M, "i4"); off = np.zeros(M, "i4"); cdf = np.zeros((M, L), "i4"); scale = rng.uniform(0.3, 4.0, M)
for c in range(M):
    maxv = int(rng.integers(10, L - 2)); cl[c] = maxv + 2; off[c] = -(maxv // 2)
    s = np.arange(maxv) + off[c]
    p = np.exp(-np.abs(s) / scale[c]); p = np.maximum(1, np.floor(p / p.sum() * (65536 - maxv - 8))).astype(int)
    f = np.concatenate([p, [4]]); f[np.argmax(f)] += 65536 - f.sum()
    cdf[c, :maxv + 2] = np.concatenate([[0], np.cumsum(f)]); cdf[c, maxv + 2:] = 65536
w = os.path.join(tmp, "w.bin")
bf.write_weights(w, [conv(3, N_), conv(N_, N_), conv(N_, N_), conv(N_, M)], [gdn(N_)] * 3, [deconv(M, N_), deconv(N_, N_), deconv(N_, N_), deconv(N_, 3)], [gdn(N_)] * 3, med, off, cl, cdf)
idx = np.sort(rng.choice(M, n, replace=False)); np.savetxt(os.path.join(tmp, "c.txt"), idx, fmt="%d")
et.tables(w, os.path.join(tmp, "c.txt"), os.path.join(tmp, "t.bin"))
y = (med[idx][None, :, None] + rng.laplace(size=(NI, n, 16)) * scale[idx][None, :, None] * 1.2).astype("<f4")
y[0, 0, 0] += 500; y[1, 1, 1] -= 700                                   # symboles hors table (echappement)
y[2, 2, 2] = med[idx[2]] + 0.5; y[2, 3, 3] = med[idx[3]] - 0.5; y[2, 4, 4] = med[idx[4]] + 1.5   # demi-valeurs : arrondi pair
y.tofile(os.path.join(tmp, "y.bin"))
r = subprocess.run([exe, "enc", os.path.join(tmp, "t.bin"), os.path.join(tmp, "y.bin"), str(NI), os.path.join(tmp, "o.bin")], capture_output=True, text=True); print(r.stdout, r.stderr)
assert r.returncode == 0
r = subprocess.run([exe, "dec", os.path.join(tmp, "t.bin"), os.path.join(tmp, "o.bin"), str(NI), os.path.join(tmp, "s.bin")], capture_output=True, text=True); assert r.returncode == 0, r.stderr
S = np.fromfile(os.path.join(tmp, "s.bin"), "<i4").reshape(NI, M, 16)
E = np.zeros((NI, M, 16), "i4")
E[:, idx, :] = np.rint(y - med[idx][None, :, None]).astype("i4")      # np.rint = arrondi pair, comme torch.round
print("symboles differents apres aller-retour :", int((S != E).sum()), "sur", S.size)
assert (S == E).all()
print("TEST RANS OK")
