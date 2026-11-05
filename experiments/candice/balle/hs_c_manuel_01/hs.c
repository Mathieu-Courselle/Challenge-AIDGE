#define _POSIX_C_SOURCE 200809L

#include <time.h>
#include "kernel.h"

static float entree[128];

static float w0[128 * 128 * 5 * 5];
static float b0[128];

static float w1[128 * 128 * 5 * 5];
static float b1[128];

static float w2[192 * 128 * 3 * 3];
static float b2[192];

static float intermediaire0[128 * 2 * 2];
static float intermediaire1[128 * 4 * 4];
static float sortie[192 * 4 * 4];

static void relu(float *x, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        if (x[i] < 0.0f)
            x[i] = 0.0f;
    }
}

/*
 * Derniere convolution :
 * entree 128x4x4, sortie 192x4x4,
 * noyau 3x3, stride 1, padding 1.
 * Poids au format [sortie, entree, hauteur, largeur].
 */
static void derniere_convolution(void)
{
    for (int co = 0; co < 192; ++co) {
        for (int oy = 0; oy < 4; ++oy) {
            for (int ox = 0; ox < 4; ++ox) {
                float somme = b2[co];

                for (int ci = 0; ci < 128; ++ci) {
                    for (int ky = 0; ky < 3; ++ky) {
                        int iy = oy - 1 + ky;

                        if (iy < 0 || iy >= 4)
                            continue;

                        for (int kx = 0; kx < 3; ++kx) {
                            int ix = ox - 1 + kx;

                            if (ix < 0 || ix >= 4)
                                continue;

                            size_t wi =
                                (((size_t)co * 128 + ci) * 3 + ky)
                                * 3 + kx;

                            size_t ii =
                                ((size_t)ci * 4 + iy) * 4 + ix;

                            somme += intermediaire1[ii] * w2[wi];
                        }
                    }
                }

                sortie[(co * 4 + oy) * 4 + ox] = somme;
            }
        }
    }
}

static void hs_forward(void)
{
    convtranspose(
        entree, w0, b0, intermediaire0,
        128, 128, 1, 1
    );
    relu(intermediaire0, 128 * 2 * 2);

    convtranspose(
        intermediaire0, w1, b1, intermediaire1,
        128, 128, 2, 2
    );
    relu(intermediaire1, 128 * 4 * 4);

    derniere_convolution();
    relu(sortie, 192 * 4 * 4);
}

static double temps_secondes(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(void)
{
    lire("input.f32le", entree, 128);

    lire("w0.f32le", w0, 128 * 128 * 5 * 5);
    lire("b0.f32le", b0, 128);

    lire("w1.f32le", w1, 128 * 128 * 5 * 5);
    lire("b1.f32le", b1, 128);

    lire("w2.f32le", w2, 192 * 128 * 3 * 3);
    lire("b2.f32le", b2, 192);

    for (int i = 0; i < 5; ++i)
        hs_forward();

    const int repetitions = 100;
    double debut = temps_secondes();

    for (int i = 0; i < repetitions; ++i)
        hs_forward();

    double duree = temps_secondes() - debut;

    FILE *f = fopen("sortie_c.f32le", "wb");

    if (f == NULL) {
        perror("sortie_c.f32le");
        return EXIT_FAILURE;
    }

    if (fwrite(sortie, sizeof(float), 3072, f) != 3072) {
        fprintf(stderr, "Erreur d'ecriture\n");
        fclose(f);
        return EXIT_FAILURE;
    }

    if (fclose(f) != 0)
        return EXIT_FAILURE;

    printf("Temps moyen h_s : %.3f ms\n",
           duree * 1000.0 / repetitions);
    printf("Premiere valeur : %.8f\n", sortie[0]);

    return EXIT_SUCCESS;
}
