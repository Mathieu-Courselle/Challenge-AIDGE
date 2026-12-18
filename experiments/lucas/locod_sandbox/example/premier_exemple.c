/*
 * Premier exemple LoCod : deux accelerateurs FPGA qui tournent EN PARALLELE.
 *
 *   acc 0 : c[i] = a[i] + b[i]          (addition de deux vecteurs)
 *   acc 1 : s    = somme a[i] * b[i]    (produit scalaire)
 *   CPU   : verifie que le FPGA donne le meme resultat que le CPU
 *
 * Simulation PC  : ./run_sim.sh example/premier_exemple.c
 * HLS seule      : ./hls_only.sh example/premier_exemple.c
 * Vraie carte    : ./run_board.sh ultra96 example/premier_exemple.c
 *
 * Les 5 regles LoCod respectees ici :
 *   1. une fonction FPGA a TOUJOURS la forme  void f(struct P *param, struct R *result)
 *   2. les structures ne contiennent que des tableaux de taille fixe (pas de pointeur)
 *   3. le include, le main et les printf sont caches a Bambu par #ifndef LOCOD_FPGA
 *   4. numero d'accelerateur et nombre passe a init_locod = nombres ecrits en dur
 *   5. locod.sh lit le code par recherche de texte : le texte FPGA ou init_locod suivi
 *      d'une parenthese, jusqu'a la virgule suivante : ne pas l'ecrire
 *      ailleurs (commentaire, ou get_time_ns_FPGA(0) suivi d'une virgule)
 */
#ifndef LOCOD_FPGA
#include "locod.h"
#include <stdio.h>
#endif //LOCOD_FPGA

#define N 64

/* ---------- Accelerateur 0 : addition de vecteurs ---------- */
struct param_add  { int a[N]; int b[N]; };   /* entrees : copiees en DDR par la macro FPGA */
struct result_add { int c[N]; };              /* sorties : relues par wait_accelerator() */

void vec_add(struct param_add *param, struct result_add *result) {
    int i;
    for (i = 0; i < N; i++)
        result->c[i] = param->a[i] + param->b[i];
}

/* ---------- Accelerateur 1 : produit scalaire ---------- */
struct param_dot  { int a[N]; int b[N]; };
struct result_dot { int s; };

void dot_product(struct param_dot *param, struct result_dot *result) {
    int i, s = 0;
    for (i = 0; i < N; i++)
        s += param->a[i] * param->b[i];
    result->s = s;
}

#ifndef LOCOD_FPGA
int main(void) {
    static struct param_add  p_add;
    static struct result_add r_add, r_add_cpu;
    static struct param_dot  p_dot;
    static struct result_dot r_dot, r_dot_cpu;
    int i, ok = 1, t_add, t_dot;

    for (i = 0; i < N; i++) {            /* donnees de test */
        p_add.a[i] = p_dot.a[i] = i;
        p_add.b[i] = p_dot.b[i] = 2 * i + 1;
    }

    if (init_locod(2) != 0) { printf("init_locod a echoue\n"); return 1; }  /* 2 accelerateurs */

    /* On LANCE les deux accelerateurs (la macro FPGA n'est pas bloquante)... */
    FPGA(vec_add, &p_add, &r_add, 0);
    FPGA(dot_product, &p_dot, &r_dot, 1);
    /* ... le CPU est libre ici pendant que le FPGA calcule ... */
    /* ... puis on ATTEND chacun et on recupere son resultat. */
    wait_accelerator(&r_add, 0);
    wait_accelerator(&r_dot, 1);

    /* Duree mesuree par le FPGA lui-meme, rangee d abord dans une variable
       (voir la regle 5 en haut du fichier) */
    t_add = get_time_ns_FPGA(0);
    t_dot = get_time_ns_FPGA(1);
    printf("vec_add     : %d ns, c[0..4] = %d %d %d %d %d\n", t_add,
           r_add.c[0], r_add.c[1], r_add.c[2], r_add.c[3], r_add.c[4]);
    printf("dot_product : %d ns, s = %d\n", t_dot, r_dot.s);

    /* Meme fonctions executees sur le CPU : la reference */
    CPU(vec_add, &p_add, &r_add_cpu);
    CPU(dot_product, &p_dot, &r_dot_cpu);
    for (i = 0; i < N; i++)
        if (r_add.c[i] != r_add_cpu.c[i]) ok = 0;
    if (r_dot.s != r_dot_cpu.s) ok = 0;
    printf("Verification FPGA == CPU : %s\n", ok ? "OK" : "ERREUR");

    deinit_locod();
    return ok ? 0 : 1;
}
#endif //LOCOD_FPGA
