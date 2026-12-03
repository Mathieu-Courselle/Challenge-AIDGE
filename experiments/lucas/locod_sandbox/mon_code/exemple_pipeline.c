/*
 * Exemple de pipeline LoCod complet : petit bloc "couche de reseau de neurones".
 *
 *   acc 0 : produit matrice x vecteur 16x16 (entiers 8 bits ranges en int) + biais
 *   acc 1 : ReLU + quantification (decalage a droite) + max
 *   CPU   : prepare les donnees, enchaine les deux accelerateurs, verifie contre le CPU
 *
 * Regles LoCod :
 *   - fonctions accelerees : void f(struct P *param, struct R *result)
 *   - structures sans pointeur, tableaux de taille fixe, entiers uniquement
 *   - include, main et printf caches a Bambu par #ifndef LOCOD_FPGA
 *   - le nombre d'accelerateurs et leurs numeros sont ecrits en dur dans le main
 *   - les mots-cles lus par locod.sh n'apparaissent que dans les vrais appels
 */
#ifndef LOCOD_FPGA
#include "locod.h"
#include <stdio.h>
#endif //LOCOD_FPGA

#define DIM   16
#define SHIFT 4

/* ---------- Accelerateur 0 : y = W.x + b ---------- */
struct param_matvec  { int w[DIM][DIM]; int x[DIM]; int b[DIM]; };
struct result_matvec { int y[DIM]; };

void matvec(struct param_matvec *param, struct result_matvec *result) {
    int i, j;
    for (i = 0; i < DIM; i++) {
        int acc = param->b[i];
        for (j = 0; j < DIM; j++)
            acc += param->w[i][j] * param->x[j];
        result->y[i] = acc;
    }
}

/* ---------- Accelerateur 1 : z = max(0, y) >> SHIFT, et maximum ---------- */
struct param_relu  { int y[DIM]; };
struct result_relu { int z[DIM]; int max; };

void relu_quant(struct param_relu *param, struct result_relu *result) {
    int i, m = 0;
    for (i = 0; i < DIM; i++) {
        int v = param->y[i] > 0 ? param->y[i] >> SHIFT : 0;
        result->z[i] = v;
        if (v > m) m = v;
    }
    result->max = m;
}

#ifndef LOCOD_FPGA
int main(void) {
    static struct param_matvec  p_mv;
    static struct result_matvec r_mv, r_mv_cpu;
    static struct param_relu    p_rl;
    static struct result_relu   r_rl, r_rl_cpu;
    int i, j, ok = 1, t_mv, t_rl;

    /* Donnees deterministes, valeurs dans [-128, 127] comme de l'INT8 */
    for (i = 0; i < DIM; i++) {
        p_mv.x[i] = (i * 37) % 255 - 127;
        p_mv.b[i] = (i % 3) * 100 - 100;
        for (j = 0; j < DIM; j++)
            p_mv.w[i][j] = ((i + 1) * (j + 3) * 11) % 255 - 127;
    }

    if (init_locod(2) != 0) { printf("echec de l'initialisation LoCod\n"); return 1; }

    /* 1) produit matrice x vecteur sur l'accelerateur 0 */
    FPGA(matvec, &p_mv, &r_mv, 0);
    wait_accelerator(&r_mv, 0);
    t_mv = get_time_ns_FPGA(0);

    /* 2) ReLU + quantification sur l'accelerateur 1, a partir du resultat precedent */
    for (i = 0; i < DIM; i++) p_rl.y[i] = r_mv.y[i];
    FPGA(relu_quant, &p_rl, &r_rl, 1);
    wait_accelerator(&r_rl, 1);
    t_rl = get_time_ns_FPGA(1);

    /* 3) reference CPU */
    CPU(matvec, &p_mv, &r_mv_cpu);
    CPU(relu_quant, &p_rl, &r_rl_cpu);
    for (i = 0; i < DIM; i++) {
        if (r_mv.y[i] != r_mv_cpu.y[i]) ok = 0;
        if (r_rl.z[i] != r_rl_cpu.z[i]) ok = 0;
    }
    if (r_rl.max != r_rl_cpu.max) ok = 0;

    printf("matvec     : %d ns\n", t_mv);
    printf("relu_quant : %d ns\n", t_rl);
    printf("sortie z   :");
    for (i = 0; i < DIM; i++) printf(" %d", r_rl.z[i]);
    printf("\nmax = %d\n", r_rl.max);
    printf("Verification FPGA == CPU : %s\n", ok ? "OK" : "ERREUR");

    deinit_locod();
    return ok ? 0 : 1;
}
#endif //LOCOD_FPGA
