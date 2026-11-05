"""Visuel avant / apres compression a partir des images traitees SUR LA CARTE.

Lit :
  board_data/images.bin   images originales envoyees a la carte (uint8 RGB 64x64)
  recon.bin               images reconstruites par le programme de la carte (uint8 RGB 64x64)
  board.csv               octets, PSNR et temps mesures sur la carte pour chaque image
Ecrit : visuel_carte.png  (une ligne par image : original, reconstruite sur la carte, erreur x5)

Les images affichees sont choisies pour montrer la diversite du jeu : la mieux reconstruite, la moins bien
reconstruite, et deux intermediaires (classement par PSNR sur la carte).

Usage : python visuel_carte.py [nb_images=4] [images.bin] [recon.bin] [board.csv] [sortie.png]"""
import sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG = 64
AMPLI = 5


def charge(images, recon, csvf):
    rows = list(csv.DictReader(open(csvf)))
    n = len(rows)
    a = np.fromfile(images, dtype=np.uint8)[: n * IMG * IMG * 3].reshape(n, IMG, IMG, 3)
    r = np.fromfile(recon, dtype=np.uint8)
    if r.size != n * IMG * IMG * 3:
        raise SystemExit("recon.bin : %d octets, attendu %d (%d images)" % (r.size, n * IMG * IMG * 3, n))
    return a, r.reshape(n, IMG, IMG, 3), rows


def choisit(rows, k):
    """k images reparties du meilleur au moins bon PSNR (indices dans le fichier)."""
    ordre = sorted(range(len(rows)), key=lambda i: -float(rows[i]["psnr"]))
    if k >= len(ordre):
        return ordre
    pas = (len(ordre) - 1) / (k - 1) if k > 1 else 0
    return [ordre[int(round(j * pas))] for j in range(k)]


def figure(orig, rec, rows, idx, titre, sortie):
    n = len(idx)
    fig, ax = plt.subplots(n, 3, figsize=(10.5, 3.6 * n), squeeze=False)
    brut = IMG * IMG * 3
    for ligne, i in enumerate(idx):
        o = orig[i].astype(np.float32) / 255.0
        r = rec[i].astype(np.float32) / 255.0
        nb = int(rows[i]["bytes"])
        erreur = np.clip(np.abs(o - r).mean(axis=2) * AMPLI, 0, 1)
        ax[ligne][0].imshow(o, interpolation="nearest")
        ax[ligne][0].set_title("Original, image %d (%d octets)" % (i, brut), fontsize=10)
        ax[ligne][1].imshow(r, interpolation="nearest")
        ax[ligne][1].set_title("Carte : %d octets (%.1f:1), %.2f dB\ncompression %.0f ms, decompression %.0f ms" % (
            nb, brut / nb, float(rows[i]["psnr"]), float(rows[i]["enc_ms"]), float(rows[i]["dec_ms"])), fontsize=9)
        ax[ligne][2].imshow(erreur, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax[ligne][2].set_title("Erreur (x%d)" % AMPLI, fontsize=10)
        for a in ax[ligne]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle(titre, fontsize=12)
    fig.tight_layout()
    fig.savefig(sortie, dpi=150)
    plt.close(fig)


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    images = sys.argv[2] if len(sys.argv) > 2 else "board_data/images.bin"
    recon = sys.argv[3] if len(sys.argv) > 3 else "recon.bin"
    csvf = sys.argv[4] if len(sys.argv) > 4 else "board.csv"
    sortie = sys.argv[5] if len(sys.argv) > 5 else "visuel_carte.png"
    orig, rec, rows = charge(images, recon, csvf)
    idx = choisit(rows, k)
    for i in idx:
        print("image", i, ":", rows[i]["bytes"], "octets,", "%.2f dB" % float(rows[i]["psnr"]))
    figure(orig, rec, rows, idx, "Carte PYNQ-Z2 (CPU seul), bmshj2018_factorized qualite 3 : avant et apres compression", sortie)
    print("Image enregistree :", sortie)


if __name__ == "__main__":
    main()
