/* Mesure du code C exporte par Acetone pour l'encodeur g_a de bmshj2018_factorized (une image, 3x64x64 -> 192x4x4).
   Utilisation : ./bench_ga [N=3] [reference.bin]
     N              nombre d'executions chronometrees
     reference.bin  sortie de reference (3072 float32, issue de reference.npy) pour verifier le resultat
   Le code du reseau (model_forward) et l'image d'entree viennent de l'export Acetone, sans modification. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#include "forward.h"
#include "data/data_0_Conv_input_0.h"

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

int main(int argc, char **argv)
{
    int n = argc > 1 ? atoi(argv[1]) : 3;
    if (n < 1) n = 1;
    float *out = NULL;
    double somme = 0, mini = 1e30;
    for (int i = 0; i < n; i++) {
        double t0 = now_ms();
        model_forward(data_0_Conv_input_0, &out);
        double dt = now_ms() - t0;
        somme += dt;
        if (dt < mini) mini = dt;
        printf("execution %d/%d : %.1f ms\n", i + 1, n, dt);
        fflush(stdout);
    }
    printf("sortie : %.6f %.6f %.6f %.6f ... (3072 valeurs)\n", out[0], out[1], out[2], out[3]);
    if (argc > 2) {
        FILE *f = fopen(argv[2], "rb");
        if (!f) { printf("reference.bin introuvable : verification impossible\n"); }
        else {
            float *ref = malloc(3072 * sizeof(float));
            if (fread(ref, sizeof(float), 3072, f) != 3072) { printf("reference.bin trop court\n"); }
            else {
                double mx = 0; int diff_round = 0;
                for (int k = 0; k < 3072; k++) {
                    double d = fabs((double)out[k] - ref[k]);
                    if (d > mx) mx = d;
                    if (roundf(out[k]) != roundf(ref[k])) diff_round++;
                }
                printf("verification contre la reference : ecart max %.3e | latents arrondis differents %d / 3072 | %s\n",
                       mx, diff_round, mx < 1e-3 ? "OK" : "ECART TROP GRAND");
            }
            free(ref); fclose(f);
        }
    }
    printf("temps de l'encodeur g_a : moyenne %.1f ms, meilleur %.1f ms (%d executions)\n", somme / n, mini, n);
    return 0;
}
