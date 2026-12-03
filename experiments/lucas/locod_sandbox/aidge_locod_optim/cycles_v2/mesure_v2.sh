#!/usr/bin/env bash
# Cycles de l'accelerateur v2 (simulation au cycle pres Bambu + Verilator, options de locod.sh).
# Usage : ./mesure_v2.sh fichier.c "options bambu" nb_appels
set -e
SRC="$(realpath "$1")"; OPT="${2:--O3 --clock-period=7}"; NB="${3:-1}"
W="/tmp/mesure_v2_$NB_$$"; rm -rf "$W"; mkdir -p "$W"; cp "$SRC" "$W/acc.c"
echo '<?xml version="1.0"?><function><testbench/></function>' > "$W/tb.xml"
BAMBU_OPT="--generate-interface=MINIMAL --memory-allocation-policy=LSS --channels-type=MEM_ACC_11 --memory-ctrl-type=D21 --addr-bus-bitsize=32 --data-bus-bitsize=32 $OPT -DNB_APPELS=$NB"
docker run --rm -u $(id -u):$(id -g) -v "$W":/workdir locod-panda bash -c \
  "bambu $BAMBU_OPT --top-fname=sim_top --simulate --simulator=VERILATOR --generate-tb=tb.xml acc.c > bambu.log 2>&1" || true
echo "$OPT, $NB appel(s) : $(grep -m1 'Total cycles' "$W/bambu.log" | grep -o '[0-9]* cycles') | $(grep -m1 -i 'Estimated number of DSPs' "$W/bambu.log" | sed 's/^ *//') | $(grep -c -i 'error' "$W/bambu.log") erreur(s)"
grep -i -m3 "error" "$W/bambu.log" || true
