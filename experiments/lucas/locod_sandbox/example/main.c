/*
 * Exemple LoCod : mini "encodeur" facon Balle, reparti CPU / FPGA.
 *
 *   image 32x32 --[acc 0 : conv 3x3 stride 2 + ReLU]--> carte 16x16   (FPGA)
 *               --[acc 1 : quantification round(y/Q)]--> latents        (FPGA)
 *               --[entropie empirique -> debit estime en bits]          (CPU)
 *
 * Ce fichier respecte TOUTES les regles LoCod, il est donc utilisable tel
 * quel avec le vrai outil :  ./locod.sh -t ultra96 -f main.c
 *   - fonctions FPGA : void f(struct X *param, struct Y *result)
 *   - structures sans pointeur, tableaux de taille fixe
 *   - entiers / virgule fixe (ideal pour Bambu HLS : pas de float, pas de libc)
 *   - #ifndef LOCOD_FPGA autour de l'include et du main (Bambu ne voit que
 *     les fonctions)
 */
#ifndef LOCOD_FPGA
#include "locod.h"
#include <stdio.h>
#include <math.h>
#endif //LOCOD_FPGA

#define IMG    32          /* image d'entree IMG x IMG                 */
#define OUT    16          /* sortie apres stride 2                     */
#define QSHIFT 8           /* poids en virgule fixe Q8 (x256)           */
#define QSTEP  16          /* pas de quantification des latents         */

/* ---------- Accelerateur 0 : convolution 3x3, stride 2, ReLU ---------- */
struct param_conv {
    int img[IMG][IMG];
    int w[3][3];           /* noyau en Q8 */
    int bias;
};
struct result_conv {
    int y[OUT][OUT];
};

void conv3x3_s2(struct param_conv *param, struct result_conv *result) {
    int i, j, ki, kj;
    for (i = 0; i < OUT; i++) {
        for (j = 0; j < OUT; j++) {
            int acc = param->bias;
            for (ki = 0; ki < 3; ki++) {
                for (kj = 0; kj < 3; kj++) {
                    int r = 2 * i + ki - 1;      /* padding de 1 */
                    int c = 2 * j + kj - 1;
                    if (r >= 0 && r < IMG && c >= 0 && c < IMG)
                        acc += param->img[r][c] * param->w[ki][kj];
                }
            }
            acc = acc >> QSHIFT;                 /* retour en entier */
            result->y[i][j] = acc > 0 ? acc : 0; /* ReLU */
        }
    }
}

/* ---------- Accelerateur 1 : quantification (ŷ = round(y / QSTEP)) ---------- */
struct param_quant {
    int y[OUT][OUT];
};
struct result_quant {
    int q[OUT][OUT];
    int nb_zeros;
};

void quantize(struct param_quant *param, struct result_quant *result) {
    int i, j;
    result->nb_zeros = 0;
    for (i = 0; i < OUT; i++) {
        for (j = 0; j < OUT; j++) {
            int q = (param->y[i][j] + QSTEP / 2) / QSTEP;   /* arrondi */
            result->q[i][j] = q;
            if (q == 0) result->nb_zeros++;
        }
    }
}

#ifndef LOCOD_FPGA
/* ---------- CPU : estimation du debit (entropie empirique, cf. Shannon) ---------- */
static double estimate_bits(int q[OUT][OUT]) {
    int hist[256] = {0}, i, j, v;
    double bits = 0.0;
    for (i = 0; i < OUT; i++)
        for (j = 0; j < OUT; j++) {
            v = q[i][j]; if (v < 0) v = 0; if (v > 255) v = 255;
            hist[v]++;
        }
    for (v = 0; v < 256; v++)
        if (hist[v]) {
            double p = (double)hist[v] / (OUT * OUT);
            bits += -hist[v] * log2(p);        /* somme de -log2 p(x) */
        }
    return bits;
}

int main(void) {
    static struct param_conv  p_conv;
    static struct result_conv r_conv, r_conv_cpu;
    static struct param_quant p_quant;
    static struct result_quant r_quant;
    int i, j, ok = 1;

    /* Image de test : degrade + carre clair (zone lisse + contours) */
    for (i = 0; i < IMG; i++)
        for (j = 0; j < IMG; j++)
            p_conv.img[i][j] = 4 * j + ((i >= 10 && i <= 20 && j >= 10 && j <= 20) ? 100 : 0);

    /* Noyau "detecteur de contours" (Laplacien) en Q8 */
    {
        int k[3][3] = { {-256, -256, -256}, {-256, 2048, -256}, {-256, -256, -256} };
        memcpy(p_conv.w, k, sizeof(k));
        p_conv.bias = 0;
    }

    if (init_locod(2) != 0) { printf("init_locod a echoue\n"); return 1; }

    /* 1) Convolution sur le FPGA (accelerateur 0) */
    FPGA(conv3x3_s2, &p_conv, &r_conv, 0);
    wait_accelerator(&r_conv, 0);
    printf("conv3x3_s2 sur FPGA : %d ns\n", get_time_ns_FPGA(0));

    /* Verification : meme fonction sur CPU -> resultat identique attendu */
    CPU(conv3x3_s2, &p_conv, &r_conv_cpu);
    for (i = 0; i < OUT; i++)
        for (j = 0; j < OUT; j++)
            if (r_conv.y[i][j] != r_conv_cpu.y[i][j]) ok = 0;
    printf("Verification FPGA == CPU : %s\n", ok ? "OK" : "ERREUR");

    /* 2) Quantification sur le FPGA (accelerateur 1) */
    memcpy(p_quant.y, r_conv.y, sizeof(p_quant.y));
    FPGA(quantize, &p_quant, &r_quant, 1);
    wait_accelerator(&r_quant, 1);
    printf("quantize sur FPGA   : %d ns\n", get_time_ns_FPGA(1));

    /* 3) Debit estime sur le CPU */
    {
        double bits = estimate_bits(r_quant.q);
        printf("\nLatents nuls : %d / %d\n", r_quant.nb_zeros, OUT * OUT);
        printf("Debit estime : %.1f bits pour %d pixels = %.3f bpp (contre 8 bpp brut)\n",
               bits, IMG * IMG, bits / (IMG * IMG));
    }

    printf("\nLatents quantifies (16x16) :\n");
    for (i = 0; i < OUT; i++) {
        for (j = 0; j < OUT; j++) printf("%3d", r_quant.q[i][j]);
        printf("\n");
    }

    deinit_locod();
    return 0;
}
#endif //LOCOD_FPGA
