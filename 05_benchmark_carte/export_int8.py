"""Ecrit int8.bin (noyaux int8 de balle.c) a partir de qat_q3_int8.npz produit par 08_affinage/affiner_qat.py.
Usage : python3 export_int8.py ../08_affinage/qat_q3_int8.npz board_data_qat/int8.bin
Le fichier weights.bin du meme dossier doit venir du MEME modele QAT : QAT_PTH=../08_affinage/qat_q3.pth python3 export_for_board.py 200 3 board_data_qat
(GDN, biais, medianes et tables du codeur entropique viennent de weights.bin ; les convolutions viennent de int8.bin)."""
import sys
import numpy as np
from balle_format import write_int8

src, dst = sys.argv[1], sys.argv[2]
z = np.load(src)
layers = []
for i in range(8):
    wq = z["conv%d_w_int8" % i]
    layers.append(dict(wq=wq, sw=z["conv%d_echelle_poids" % i], amax=float(z["conv%d_amax_entree" % i]), transposed=i >= 4))
    print("couche %d : poids %s, amplitude d'entree %.4f" % (i, tuple(wq.shape), float(z["conv%d_amax_entree" % i])))
write_int8(dst, layers)
print("ecrit :", dst)
