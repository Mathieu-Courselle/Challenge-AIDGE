"""Fichier de tables RAN1 lu par rans_enc.c : medianes, offsets, longueurs de CDF, CDF, liste des canaux actifs.
Usage : python3 export_tables.py SOURCE CANAUX SORTIE
  SOURCE : modele affine de l'equipe (modele_q8n128.pth.tar, charge comme evaluer_latents_q8.py : PyTorch + modele_q8.py du meme dossier ;
           sans PyTorch, lecture directe des tables stockees dans le fichier)  ou  weights.bin (format BAL1, modele balle.c)
  CANAUX : canaux_latents.json de l'equipe (cle "canaux_actifs")  ou  fichier texte, un indice par ligne (locod_data/canaux_actifs.txt)"""
import sys, os, json, struct
import numpy as np

def depuis_bal1(chemin):
    d = open(chemin, "rb").read()
    assert d[:4] == b"BAL1", "pas un fichier BAL1"
    N, M, L = struct.unpack("<3i", d[4:16])
    cia, coa, cis, cos_ = [3, N, N, N], [N, N, N, M], [M, N, N, N], [N, N, N, 8]
    nf = 0
    for i in range(4):
        nf += 25 * cia[i] * coa[i] + coa[i] + (N * N + N if i < 3 else 0)
    for i in range(4):
        nf += 25 * cis[i] * cos_[i] + cos_[i] + (N * N + N if i < 3 else 0)
    p = 16 + 4 * nf
    med = np.frombuffer(d, "<f4", M, p); p += 4 * M
    off = np.frombuffer(d, "<i4", M, p); p += 4 * M
    cl = np.frombuffer(d, "<i4", M, p); p += 4 * M
    cdf = np.frombuffer(d, "<i4", M * L, p).reshape(M, L); p += 4 * M * L
    assert p == len(d), "taille inattendue de weights.bin (%d octets lus sur %d)" % (p, len(d))
    return med, off, cl, cdf

def depuis_pth(chemin):
    try:                                             # chemin normal : exactement le modele de evaluer_latents_q8.py (tables recalculees par update(force=True))
        sys.path.insert(0, os.path.dirname(os.path.abspath(chemin)))
        from modele_q8 import charger
        eb = charger(chemin).entropy_bottleneck
        return (eb._get_medians().detach().reshape(-1).numpy().astype("<f4"), eb._offset.numpy().astype("<i4"),
                eb._cdf_length.numpy().astype("<i4"), eb._quantized_cdf.numpy().astype("<i4"))
    except ImportError:                              # sans PyTorch : tables stockees dans le checkpoint
        from lit_pth import lire
        print("ATTENTION : PyTorch absent, tables lues telles que stockees dans le fichier (non recalculees)")
        sd = lire(chemin)
        return (sd["entropy_bottleneck.quantiles"][:, 0, 1].astype("<f4"), sd["entropy_bottleneck._offset"].astype("<i4"),
                sd["entropy_bottleneck._cdf_length"].astype("<i4"), sd["entropy_bottleneck._quantized_cdf"].astype("<i4"))

def canaux(chemin):
    t = open(chemin).read()
    return np.array(json.loads(t)["canaux_actifs"] if chemin.endswith(".json") else [int(l) for l in t.split()], dtype="<i4")

def tables(source, fichier_canaux, sortie):
    med, off, cl, cdf = depuis_bal1(source) if source.endswith(".bin") else depuis_pth(source)
    M, L = cdf.shape
    idx = canaux(fichier_canaux)
    assert idx.size > 0 and idx.min() >= 0 and idx.max() < M and np.all(np.diff(idx) > 0), "liste de canaux actifs invalide"
    assert all(cdf[c, cl[c] - 1] == 65536 for c in range(M)), "CDF mal formees"
    with open(sortie, "wb") as f:
        f.write(b"RAN1" + struct.pack("<3i", M, L, idx.size))
        for a in (idx, med, off, cl, cdf): f.write(np.ascontiguousarray(a).tobytes())
    print("%s : M=%d, CDFL=%d, %d canaux actifs, %d octets" % (sortie, M, L, idx.size, 16 + 4 * (idx.size + 3 * M + M * L)))

if __name__ == "__main__":
    if len(sys.argv) != 4: sys.exit(__doc__)
    tables(*sys.argv[1:])
