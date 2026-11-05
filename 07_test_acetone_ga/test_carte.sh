#!/bin/bash
# Teste le code C exporte par Acetone (encodeur g_a de bmshj2018_factorized) sur le CPU de la carte PYNQ-Z2.
# A lancer depuis Debian (Docker demarre : sudo service docker start), carte branchee.
# Usage : bash test_carte.sh [dossier_export=export_ga] [N=3]
#   OMP=1 bash test_carte.sh ...   active OpenMP (2 coeurs) : necessite libgomp sur la carte, a essayer seulement ensuite
# Reglages : BOARD_IP (defaut 192.168.0.10), WIN_STAGE (dossier d'echange cote Windows, defaut /mnt/c/Users/hugop/balle_carte)
# Le mot de passe de la carte est demande 2 fois (envoi, lancement).
set -e
E=${1:-export_ga}
N=${2:-3}
BOARD_IP=${BOARD_IP:-192.168.0.10}
WIN_STAGE=${WIN_STAGE:-/mnt/c/Users/hugop/balle_carte}
cd "$(dirname "$0")"
[ -f "$E/dnn/src/forward.c" ] || { echo "dossier d'export introuvable : $E (il doit contenir dnn/src/forward.c)"; exit 1; }
E=$(cd "$E" && pwd)
etape() { echo ""; echo "=== $1"; }

etape "1/4 reference ($E/reference.npy -> reference.bin)"
python3 -c "import numpy as np,sys; np.load(sys.argv[1]).astype('<f4').tofile('reference.bin')" "$E/reference.npy"

etape "2/4 compilation pour la carte (docker sdk_pynqz2, -O2)"
OMPFLAG=""
[ "${OMP:-0}" = "1" ] && OMPFLAG="-fopenmp"
docker run --rm -v "$PWD":/workdir -v "$E":/export:ro sdk_pynqz2 bash -c ". /opt/petalinux-sdk/environment-setup-* && \$CC -O2 -std=gnu11 $OMPFLAG -I/export -I/export/include -I/export/dnn -I/export/dnn/include bench_ga.c /export/dnn/src/forward.c -o bench_ga_arm -lm"
file bench_ga_arm

etape "3/4 envoi sur la carte ($BOARD_IP)"
mkdir -p "$WIN_STAGE"
cp bench_ga_arm reference.bin "$WIN_STAGE"/
( cd "$WIN_STAGE" && scp.exe bench_ga_arm reference.bin root@"$BOARD_IP":/home/root/ )

etape "4/4 lancement sur la carte ($N executions, chacune de quelques secondes)"
# pas de tube cote Windows : sinon le mot de passe et la progression ne s'affichent pas
ssh.exe root@"$BOARD_IP" "cd /home/root && chmod +x bench_ga_arm && ./bench_ga_arm $N reference.bin"
