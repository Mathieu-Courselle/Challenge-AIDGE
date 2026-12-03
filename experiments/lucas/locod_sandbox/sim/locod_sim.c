/*
 * locod_sim.c - implementation SIMULEE de l'API LoCod (meme API que locod.c).
 *
 * Reproduit fidelement le comportement de la vraie bibliotheque :
 *   - une "DDR partagee" (tableau en RAM) ou chaque accelerateur a sa zone
 *     param+result alignee sur 4 Kio, comme init_accelerator_memory() sur carte
 *   - des registres de controle (start / end / duree) comme axi_reg
 *   - l'"accelerateur" lit ses entrees et ecrit ses sorties DANS la zone
 *     partagee (jamais dans les variables du main), comme le vrai FPGA via AXI
 *   - wait_accelerator() attend le bit "end" puis recopie le resultat
 *
 * Difference avec la carte : ici l'accelerateur s'execute de facon synchrone
 * au moment du start (pas de vrai parallelisme), et la "duree FPGA" est le
 * temps CPU du PC, pas un nombre de cycles a 100 MHz.
 */
#include "locod.h"
#include <time.h>

#define SIM_MAX_ACC   16
#define SIM_DDR_SIZE  (16 * 1024 * 1024)   /* 16 Mio de "DDR" simulee */
#define SIM_PAGE      4096

typedef struct {
	int offset, param_len, result_len;
	locod_sim_fct_t fct;
	const char *name;
	int end;              /* bit "status_end_process" */
	long long duration_ns;/* registre "duration_count_latched" */
} sim_acc_t;

static unsigned char *ddr = NULL;
static int next_off = 0;
static int nb_acc = 0;
static sim_acc_t acc[SIM_MAX_ACC];

static long long now_ns(void) {
	struct timespec ts; timespec_get(&ts, TIME_UTC);
	return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

int init_locod(int n) {
	if (n <= 0 || n > SIM_MAX_ACC) { fprintf(stderr, "[sim] nb_acc invalide (%d)\n", n); return -1; }
	ddr = calloc(1, SIM_DDR_SIZE);
	if (!ddr) return -1;
	nb_acc = n; next_off = 0;
	memset(acc, 0, sizeof(acc));
	printf("[sim] init_locod(%d) : reset des accelerateurs, DDR partagee simulee = %d Mio\n", n, SIM_DDR_SIZE >> 20);
	return 0;
}

void locod_sim_bind(int a, locod_sim_fct_t f, const char *name) {
	if (a < 0 || a >= nb_acc) { fprintf(stderr, "[sim] ERREUR : accelerateur %d >= init_locod(%d)\n", a, nb_acc); exit(1); }
	acc[a].fct = f; acc[a].name = name;
}

int init_accelerator_memory(int param_len, int result_len, int a) {
	int off = next_off;
	if (off % SIM_PAGE) off += SIM_PAGE - (off % SIM_PAGE);   /* alignement 4 Kio comme sur carte */
	if (off + param_len + result_len > SIM_DDR_SIZE) { fprintf(stderr, "[sim] DDR simulee pleine\n"); return -1; }
	acc[a].offset = off; acc[a].param_len = param_len; acc[a].result_len = result_len;
	next_off = off + param_len + result_len;
	printf("[sim] acc %d (%s) : param @DDR+0x%06x (%d o), result @DDR+0x%06x (%d o)\n",
	       a, acc[a].name, off, param_len, off + param_len, result_len);
	return 0;
}

int cp_param_and_result_to_accel_memory(void *param, void *result, int a) {
	memcpy(ddr + acc[a].offset, param, acc[a].param_len);
	memcpy(ddr + acc[a].offset + acc[a].param_len, result, acc[a].result_len);
	return 0;
}

int cp_result_from_accel_memory(void *result, int a) {
	memcpy(result, ddr + acc[a].offset + acc[a].param_len, acc[a].result_len);
	return 0;
}

int start_accelerator(int a) {
	long long t0;
	acc[a].end = 0;
	t0 = now_ns();
	/* L'accelerateur travaille sur la memoire partagee, pas sur les variables du CPU */
	acc[a].fct(ddr + acc[a].offset, ddr + acc[a].offset + acc[a].param_len);
	acc[a].duration_ns = now_ns() - t0;
	acc[a].end = 1;
	return 0;
}

int wait_accelerator(void *result, int a) {
	while (!acc[a].end) { /* polling du bit end, comme sur carte */ }
	return cp_result_from_accel_memory(result, a);
}

int get_time_ns_FPGA(int a) { return (int)acc[a].duration_ns; }

int deinit_locod(void) {
	free(ddr); ddr = NULL; nb_acc = 0;
	printf("[sim] deinit_locod()\n");
	return 0;
}
