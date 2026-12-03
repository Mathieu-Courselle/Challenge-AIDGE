#!/usr/bin/env bash
# Compile et lance un programme LoCod en SIMULATION sur PC (aucun FPGA requis).
# Usage : ./run_sim.sh [fichier.c]      (defaut : example/main.c)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="${1:-$HERE/example/main.c}"
NAME="$(basename "$SRC" .c)"
if command -v gcc >/dev/null; then
  CC=gcc                                                    # Linux / WSL
else
  CC="$HERE/../LoCod/.venv_tools/Scripts/python.exe -m ziglang cc"   # Windows
fi
mkdir -p "$HERE/build"
# -I sim en premier : c'est le locod.h de simulation qui est pris
$CC -std=gnu11 -O2 -Wall -I "$HERE/sim" "$SRC" "$HERE/sim/locod_sim.c" -lm -o "$HERE/build/$NAME-sim"
"$HERE/build/$NAME-sim"
