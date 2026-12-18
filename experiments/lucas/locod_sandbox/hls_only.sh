#!/usr/bin/env bash
# Etape 2 de LoCod SEULE : convertit chaque fonction passee a FPGA() en Verilog
# avec Bambu (dans Docker), exactement avec les options de locod.sh.
# Ne demande ni Vivado ni carte. Usage : ./hls_only.sh [main.c]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="${1:-$HERE/example/main.c}"
IMG="${PANDA_DOCKER_IMG:-locod-panda}"
OUT="$HERE/build/hls"
BAMBU_OPT="--writer=V --generate-interface=MINIMAL --memory-allocation-policy=LSS --channels-type=MEM_ACC_11 --memory-ctrl-type=D21 --addr-bus-bitsize=32 --data-bus-bitsize=32 -DLOCOD_FPGA ${BAMBU_OPTIM:--O0}"

mkdir -p "$OUT"; cp "$SRC" "$OUT/main.c"
FUNCS=$(grep -oP '(?<=FPGA\().*?(?=,)' "$SRC" | sort -u)   # meme extraction que locod.sh
for F in $FUNCS; do
  echo "== Bambu : $F -> $F.v"
  docker run --rm -u $(id -u):$(id -g) -v "$OUT":/workdir "$IMG" bash -c \
    "mkdir -p b_$F && cd b_$F && bambu $BAMBU_OPT --top-fname=$F ../main.c > ../$F.log 2>&1; cp $F.v ../ ; cd .. ; rm -rf b_$F"
  ls -la "$OUT/$F.v"
done
echo "Verilog genere dans $OUT"
