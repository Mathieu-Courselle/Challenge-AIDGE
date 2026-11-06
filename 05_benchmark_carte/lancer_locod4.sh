#!/bin/bash
# Teste locod-cpu 4 + fpga 3.bin sur N images du dataset : envoi, encodage sur la carte une image apres l'autre,
# recuperation des latents, planche avant / apres (original | PyTorch | carte).
# A lancer depuis Debian, dans 05_benchmark_carte, venv-cai actif :
#   source ~/venv-cai/bin/activate
#   bash lancer_locod4.sh 6        6 images (chaque image prend quelques secondes)
# Equivalent : bash lancer_banc.sh 6 locod4
# Reglages : BOARD_IP, WIN_STAGE, FPGA_BIN, LOCOD_BIN (defauts : "fpga 3.bin" et "locod-cpu 4" dans Telechargements)
# Le mot de passe de la carte est demande 4 fois (envoi, lancement, deux recuperations).
set -e
N=${1:-6}
BOARD_IP=${BOARD_IP:-192.168.0.10}
WIN_STAGE=${WIN_STAGE:-/mnt/c/Users/hugop/balle_carte}
FPGA_BIN=${FPGA_BIN:-/mnt/c/Users/hugop/Downloads/fpga 3.bin}
LOCOD_BIN=${LOCOD_BIN:-/mnt/c/Users/hugop/Downloads/locod-cpu 4}
cd "$(dirname "$0")"
etape() { echo ""; echo "=== $1"; }

etape "1/6 choix de $N images du dataset (PNG 64x64)"
[ -f "$FPGA_BIN" ] && [ -f "$LOCOD_BIN" ] || { echo "fichiers introuvables : $FPGA_BIN / $LOCOD_BIN"; exit 1; }
python3 prep_locod4.py "$N"

etape "2/6 dossier d'echange ($WIN_STAGE)"
mkdir -p "$WIN_STAGE"
rm -f "$WIN_STAGE"/img4_*.png "$WIN_STAGE"/lat4_all.bin "$WIN_STAGE"/resultats_locod4.txt "$WIN_STAGE"/diag4.txt
cp "$FPGA_BIN" "$WIN_STAGE/fpga3.bin"
cp "$LOCOD_BIN" "$WIN_STAGE/locod4"
cp board_run_locod4.sh "$WIN_STAGE/"
cp board_data/png4/img4_*.png "$WIN_STAGE/"

etape "3/6 envoi sur la carte ($BOARD_IP)"
( cd "$WIN_STAGE" && scp.exe fpga3.bin locod4 board_run_locod4.sh img4_*.png root@"$BOARD_IP":/home/root/ )

etape "4/6 chargement du FPGA et encodage de $N images sur la carte"
ssh.exe root@"$BOARD_IP" "cd /home/root && sh board_run_locod4.sh $N"

etape "5/6 recuperation des resultats"
( cd "$WIN_STAGE" && scp.exe root@"$BOARD_IP":/home/root/lat4_all.bin root@"$BOARD_IP":/home/root/resultats_locod4.txt . )
( cd "$WIN_STAGE" && scp.exe root@"$BOARD_IP":/home/root/diag4.txt . )
mkdir -p locod_data
cp "$WIN_STAGE/lat4_all.bin" "$WIN_STAGE/resultats_locod4.txt" "$WIN_STAGE/diag4.txt" locod_data/

etape "6/6 planche avant / apres"
python3 visuel_locod_multi.py "$N" locod_data/lat4_all.bin locod_data/resultats_locod4.txt locod_data/planche_locod4.png 2>&1 | grep -v Warning | tee locod_data/comparaison_locod4.txt
cp locod_data/planche_locod4.png /mnt/c/Users/hugop/Downloads/planche_locod4.png
echo ""
echo "Planche copiee dans Telechargements : planche_locod4.png (diagnostic de la carte : locod_data/diag4.txt)"
