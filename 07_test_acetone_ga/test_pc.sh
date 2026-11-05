#!/bin/bash
# Teste le code C exporte par Acetone (encodeur g_a de bmshj2018_factorized) sur le CPU du PC.
# Usage : bash test_pc.sh [dossier_export=export_ga] [N=5]     (par exemple : bash test_pc.sh ~/export_ga 5)
# Ne modifie pas le dossier d'export : tout est compile ici.
set -e
E=${1:-export_ga}
N=${2:-5}
cd "$(dirname "$0")"
[ -f "$E/dnn/src/forward.c" ] || { echo "dossier d'export introuvable : $E (il doit contenir dnn/src/forward.c)"; exit 1; }
E=$(cd "$E" && pwd)
echo "=== 1/3 reference ($E/reference.npy -> reference.bin)"
python3 -c "import numpy as np,sys; np.load(sys.argv[1]).astype('<f4').tofile('reference.bin')" "$E/reference.npy"
echo "=== 2/3 compilation (gcc -O2, sans OpenMP)"
gcc -O2 -std=gnu11 -I"$E" -I"$E/include" -I"$E/dnn" -I"$E/dnn/include" bench_ga.c "$E/dnn/src/forward.c" -o bench_ga_pc -lm
echo "=== 3/3 execution sur le CPU du PC ($N fois)"
./bench_ga_pc "$N" reference.bin | tee resultat_pc.txt
