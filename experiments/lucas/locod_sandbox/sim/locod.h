/*
 * locod.h - couche de SIMULATION de LoCod pour PC (Windows/Linux, sans FPGA).
 *
 * Remplace le locod.h officiel UNIQUEMENT pour la simulation :
 *  - inclut le vrai header (memes prototypes, meme macro CPU())
 *  - redefinit FPGA() pour memoriser QUELLE fonction tourne sur quel
 *    accelerateur (sur la vraie carte, c'est "cable" dans le bitstream).
 *
 * Le main.c utilisateur reste STRICTEMENT identique a celui donne a locod.sh :
 * seul le chemin d'include change a la compilation.
 */
#ifndef LOCOD_SIM_H
#define LOCOD_SIM_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TARGET_sim
#include "../../LoCod/locod-core/src/locod.h"

typedef void (*locod_sim_fct_t)(void *param, void *result);
void locod_sim_bind(int accel, locod_sim_fct_t fct, const char *name);

#undef FPGA
#define FPGA(fct, param_ptr, result_ptr, accel) do {\
	locod_sim_bind(accel, (locod_sim_fct_t)(fct), #fct);\
	init_accelerator_memory(sizeof(*param_ptr), sizeof(*result_ptr), accel);\
	cp_param_and_result_to_accel_memory(param_ptr, result_ptr, accel);\
	start_accelerator(accel);\
} while(0)

#endif /* LOCOD_SIM_H */
