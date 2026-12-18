#!/usr/bin/env bash
# Chaine LoCod COMPLETE (Linux + Docker + Vivado + SDK carte installes).
# Usage : ./run_board.sh [cible] [main.c]     cible : ultra96 | enclustra | pynqz2 | ngultra
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET="${1:-pynqz2}"; SRC="$(realpath "${2:-$HERE/example/main.c}")"
cd "$HERE/../LoCod"
source "${VIVADO_SETTINGS:-$(ls /tools/Xilinx/*/Vivado/settings64.sh /tools/Xilinx/Vivado/*/settings64.sh 2>/dev/null | sort -V | tail -1)}"
bash ./locod.sh --check -t "$TARGET" || true
bash ./locod.sh -t "$TARGET" -f "$SRC"
# Rapports Vivado (ressources, timing) ranges avec les sorties
cp submodules/locod-fpga/xilinx/rapport_*.txt locod-output/ 2>/dev/null || true
# locod.sh peut s'arreter en route sans code d'erreur : on verifie les sorties
for F in fpga.bit fpga.bin locod-cpu; do
  [ -f locod-output/$F ] || { echo "ERREUR : locod-output/$F n'a pas ete genere"; exit 1; }
done
# Timing : le pire chemin (WNS) doit etre positif, sinon le circuit peut calculer faux a 100 MHz
WNS=$(awk '/Design Timing Summary/{f=1} f && $1 ~ /^-?[0-9]+\.[0-9]+$/ {print $1; exit}' locod-output/rapport_timing.txt 2>/dev/null)
if [ -n "$WNS" ] && awk "BEGIN{exit !($WNS < 0)}"; then
  echo "ERREUR : timing non respecte (WNS = $WNS ns). Essayer BAMBU_OPTIM=\"-O3 --clock-period=7\" ou simplifier la fonction."; exit 1
fi
echo "Timing OK (WNS = ${WNS:-?} ns)"
# Le pilote Linux de la carte attend le mot de synchronisation a l'envers : 66 55 99 AA
if xxd -p locod-output/fpga.bin | tr -d '\n' | head -c 4000 | grep -q '665599aa'; then
  echo "fpga.bin : ordre des octets OK pour la carte (synchro 66 55 99 AA)"
else
  echo "ERREUR : fpga.bin n'a pas la synchro 66 55 99 AA attendue par le pilote de la carte"; exit 1
fi
echo "Sorties : $(pwd)/locod-output/  (fpga.bit, fpga.bin, locod-cpu)"
echo "Sur la carte :  fpgautil -b fpga.bin && ./locod-cpu"
