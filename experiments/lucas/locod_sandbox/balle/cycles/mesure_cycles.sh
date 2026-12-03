#!/usr/bin/env bash
# Mesure le nombre de cycles d'UNE tuile de l'accelerateur, par simulation au cycle pres (Bambu + Verilator),
# avec les options de locod.sh. Usage : ./mesure_cycles.sh fichier.c [niveau_optim, defaut -O0] [suffixe_dossier]
set -e
SRC="$(realpath "$1")"; OPT="${2:--O0}"; NB="${NB_APPELS:-1}"; HERE="$(cd "$(dirname "$0")" && pwd)"; W="$HERE/travail${3}"; rm -rf "$W"; mkdir -p "$W"
# partie FPGA du fichier (avant la partie CPU) + une fonction de test sans argument
sed -n '/^#define CIN/,/^#ifndef LOCOD_FPGA$/p' "$SRC" | sed '$d' > "$W/tuile.c"
cat >> "$W/tuile.c" <<'C'
static struct param_conv  P_T;
static struct result_conv R_T;
int sim_top(void) {
    int i, s = 0; unsigned v = 12345u;
    for (i = 0; i < X_MOTS; i++) { v = v * 1103515245u + 12345u; P_T.x[i] = (int)v; }
    for (i = 0; i < W_MOTS; i++) { v = v * 1103515245u + 12345u; P_T.w[i] = (int)v; }
    P_T.charger_poids = 1; conv_tile_0(&P_T, &R_T);
#if NB_APPELS > 1
    P_T.charger_poids = 0; conv_tile_0(&P_T, &R_T);
#endif
    for (i = 0; i < TO * OT * OT; i++) s = s * 31 + R_T.acc[i];   /* somme de controle sensible a l ordre */
    return s;
}
C
echo '<?xml version="1.0"?><function><testbench/></function>' > "$W/tb.xml"
BAMBU_OPT="--generate-interface=MINIMAL --memory-allocation-policy=LSS --channels-type=MEM_ACC_11 --memory-ctrl-type=D21 --addr-bus-bitsize=32 --data-bus-bitsize=32 $OPT -DNB_APPELS=$NB"
docker run --rm -u $(id -u):$(id -g) -v "$W":/workdir locod-panda bash -c \
  "bambu $BAMBU_OPT --top-fname=sim_top --simulate --simulator=VERILATOR --generate-tb=tb.xml tuile.c > bambu.log 2>&1" || true
echo "$OPT, $NB appel(s) : $(grep -m1 'Total cycles' "$W/bambu.log" | grep -o '[0-9]* cycles') | $(grep -m1 'Estimated number of DSPs' "$W/bambu.log" | sed 's/^ *//') | $(grep -c -i 'error' "$W/bambu.log") erreur(s)"
