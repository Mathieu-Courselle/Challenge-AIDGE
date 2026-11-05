#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <time.h>

#include "forward.h"
#include "data/data_0_Conv_input_0.h"

static double temps_secondes(void)
{
    struct timespec instant;
    clock_gettime(CLOCK_MONOTONIC, &instant);

    return instant.tv_sec + instant.tv_nsec * 1e-9;
}

int main(void)
{
    float *sortie = NULL;
    const int repetitions = 100;

    /* Échauffement : non compté dans la mesure. */
    for (int i = 0; i < 5; ++i) {
        model_forward(data_0_Conv_input_0, &sortie);
    }

    double debut = temps_secondes();

    for (int i = 0; i < repetitions; ++i) {
        model_forward(data_0_Conv_input_0, &sortie);
    }

    double duree = temps_secondes() - debut;

    printf("Nombre d'executions : %d\n", repetitions);
    printf("Temps moyen encodeur : %.3f ms\n",
           duree * 1000.0 / repetitions);

    /* Utiliser la sortie sans afficher tout le tenseur. */
    printf("Premiere valeur de sortie : %.8f\n", sortie[0]);

    return 0;
}
