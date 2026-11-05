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

int main(void)
{
    static float entree[128 * 2 * 2];
    static float poids[128 * 128 * 5 * 5];
    static float biais[128];
    static float sortie[128 * 4 * 4];

    lire("input.f32le", entree, 128 * 2 * 2);
    lire("weight.f32le", poids, 128 * 128 * 5 * 5);
    lire("bias.f32le", biais, 128);

    convtranspose(
        entree, poids, biais, sortie,
        128, 128, 2, 2
    );

    FILE *f = fopen("sortie_c.f32le", "wb");

    if (f == NULL) {
        perror("sortie_c.f32le");
        return EXIT_FAILURE;
    }

    if (fwrite(sortie, sizeof(float), 128 * 4 * 4, f)
        != 128 * 4 * 4) {
        fprintf(stderr, "Erreur d'ecriture\n");
        fclose(f);
        return EXIT_FAILURE;
    }

    if (fclose(f) != 0)
        return EXIT_FAILURE;

    printf("Calcul termine : 2048 valeurs enregistrees.\n");
    return EXIT_SUCCESS;
}

