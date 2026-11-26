#include <stdio.h>
#include <stdlib.h>

/* Lire exactement n nombres float32 depuis un fichier. */
static void lire(const char *nom, float *tableau, size_t n)
{
    FILE *f = fopen(nom, "rb");

    if (f == NULL) {
        perror(nom);
        exit(EXIT_FAILURE);
    }

    if (fread(tableau, sizeof(float), n, f) != n) {
        fprintf(stderr, "Lecture incomplete : %s\n", nom);
        fclose(f);
        exit(EXIT_FAILURE);
    }

    fclose(f);
}

/*
 * Convolution transposee :
 * - batch = 1
 * - entree/sortie : CHW
 * - poids : [canal entree, canal sortie, 5, 5]
 * - stride = 2, padding = 2, output_padding = 1
 * - dilation = 1, groupes = 1
 *
 * Pour ces parametres : hauteur et largeur de sortie
 * sont le double de celles de l'entree.
 */
static void convtranspose(
    const float *entree,
    const float *poids,
    const float *biais,
    float *sortie,
    int cin, int cout,
    int hin, int win)
{
    const int hout = 2 * hin;
    const int wout = 2 * win;

    /* Initialiser chaque canal avec son biais. */
    for (int co = 0; co < cout; ++co) {
        for (int oy = 0; oy < hout; ++oy) {
            for (int ox = 0; ox < wout; ++ox) {
                sortie[(co * hout + oy) * wout + ox] = biais[co];
            }
        }
    }

    /* Distribuer les contributions de chaque valeur d'entree. */
    for (int ci = 0; ci < cin; ++ci) {
        for (int iy = 0; iy < hin; ++iy) {
            for (int ix = 0; ix < win; ++ix) {
                float valeur = entree[(ci * hin + iy) * win + ix];

                for (int co = 0; co < cout; ++co) {
                    for (int ky = 0; ky < 5; ++ky) {
                        int oy = iy * 2 - 2 + ky;

                        if (oy < 0 || oy >= hout)
                            continue;

                        for (int kx = 0; kx < 5; ++kx) {
                            int ox = ix * 2 - 2 + kx;

                            if (ox < 0 || ox >= wout)
                                continue;

                            size_t wi =
                                (((size_t)ci * cout + co) * 5 + ky)
                                * 5 + kx;

                            size_t si =
                                ((size_t)co * hout + oy) * wout + ox;

                            sortie[si] += valeur * poids[wi];
                        }
                    }
                }
            }
        }
    }
}

