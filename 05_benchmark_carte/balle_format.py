"""Ecriture du fichier de poids lu par balle.c (numpy uniquement, sans PyTorch).

Entrees (en disposition PyTorch) :
  convs_a : 4 x (w[co,ci,5,5], b[co])        encodeur  (nn.Conv2d)
  gdns_a  : 3 x (gamma[C,C], beta[C])         GDN  : out_i = x_i / sqrt(beta_i + sum_j gamma_ij * x_j^2)
  convs_s : 4 x (w[ci,co,5,5], b[co])        decodeur (nn.ConvTranspose2d)
  gdns_s  : 3 x (gamma[C,C], beta[C])         IGDN : out_i = x_i * sqrt(...)
  medians[M], offsets[M], cdf_len[M], cdf[M,L]  : modele entropique (EntropyBottleneck)
Disposition ecrite : conv / deconv -> [ky][kx][ci][co] ; gamma -> [ci][co].
La derniere deconvolution (3 canaux de sortie) est completee a 8 canaux avec des zeros.
"""
import struct
import numpy as np

def _f32(a):
    return np.ascontiguousarray(a, dtype="<f4").tobytes()

def _i32(a):
    return np.ascontiguousarray(a, dtype="<i4").tobytes()

def write_weights(path, convs_a, gdns_a, convs_s, gdns_s, medians, offsets, cdf_len, cdf):
    N = convs_a[0][0].shape[0]
    M = convs_a[3][0].shape[0]
    L = cdf.shape[1]
    assert len(convs_a) == 4 and len(convs_s) == 4 and len(gdns_a) == 3 and len(gdns_s) == 3
    with open(path, "wb") as f:
        f.write(b"BAL1" + struct.pack("<3i", N, M, L))
        for i in range(4):
            w, b = convs_a[i]                                  # [co,ci,ky,kx]
            f.write(_f32(w.transpose(2, 3, 1, 0)))            # -> [ky][kx][ci][co]
            f.write(_f32(b))
            if i < 3:
                gamma, beta = gdns_a[i]
                f.write(_f32(gamma.T)); f.write(_f32(beta))   # gamma[co][ci] -> [ci][co]
        for i in range(4):
            w, b = convs_s[i]                                  # [ci,co,ky,kx]
            if i == 3:                                         # 3 -> 8 canaux de sortie
                wp = np.zeros((w.shape[0], 8, 5, 5), dtype=np.float32); wp[:, :w.shape[1]] = w
                bp = np.zeros(8, dtype=np.float32); bp[:b.shape[0]] = b
                w, b = wp, bp
            f.write(_f32(w.transpose(2, 3, 0, 1)))            # -> [ky][kx][ci][co]
            f.write(_f32(b))
            if i < 3:
                gamma, beta = gdns_s[i]
                f.write(_f32(gamma.T)); f.write(_f32(beta))
        f.write(_f32(medians)); f.write(_i32(offsets)); f.write(_i32(cdf_len)); f.write(_i32(cdf))


def quantifie_par_canal(w, sa):
    """Methode de l'equipe pour une convolution de g_a (couches 1 a 3) : echelle d'activation PAR CANAL D'ENTREE sa[ci],
    compensee dans les poids  w'[co,ci] = w[co,ci] * sa[ci]  ; poids int8 symetriques, une echelle par canal de sortie.
    Entree de la couche : int8 = arrondi(x / sa[ci]) ; sortie = biais + somme(int8 * poids_int8) * sc[co].
    w : [co,ci,5,5] float32 ; sa : [ci]. Retourne (w_int8 [co,ci,5,5], sc [co], invc [ci])."""
    w = np.asarray(w, dtype=np.float64); sa = np.asarray(sa, dtype=np.float64)
    w1 = w * sa[None, :, None, None]
    sc = np.maximum(np.abs(w1).max(axis=(1, 2, 3)), 1e-12) / 127.0
    wq = np.clip(np.rint(w1 / sc[:, None, None, None]), -127, 127).astype(np.int8)
    return wq, sc.astype(np.float32), (1.0 / sa).astype(np.float32)


def write_int8_pc(path, couches):
    """Fichier QI8B lu par balle.c (BALLE_INT8=...) : 3 couches de g_a (conv2, conv4, conv6 du modele),
    couches = 3 x (w_int8[co,ci,5,5], sc[co], invc[ci]).
    Format : "QI8B", int32 3, puis par couche : int32 {cin, cin, cout}, float32 invc[cin], float32 sc[cout], int8 w[ky][kx][ci][co]."""
    assert len(couches) == 3
    with open(path, "wb") as f:
        f.write(b"QI8B" + struct.pack("<i", 3))
        for wq, sc, invc in couches:
            co, ci = wq.shape[:2]
            assert ci % 8 == 0 and co % 8 == 0 and wq.dtype == np.int8 and wq.min() >= -127
            f.write(struct.pack("<3i", ci, ci, co))
            f.write(_f32(invc)); f.write(_f32(sc))
            f.write(np.ascontiguousarray(wq.transpose(2, 3, 1, 0)).tobytes())
