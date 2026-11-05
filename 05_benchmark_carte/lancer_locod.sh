#!/bin/bash
# Teste le nouveau locod-cpu (image lue au lancement) avec son bitstream sur N images : envoi, chargement du FPGA,
# encodage chronometre de chaque image, comparaison avec PyTorch.
# A lancer depuis Debian, dans 05_benchmark_carte, venv-cai actif (torch + compressai pour la reference) :
#   source ~/venv-cai/bin/activate
#   bash lancer_locod.sh 3        3 images (conseille : une image dure plusieurs minutes avec le design actuel)
# Equivalent : bash lancer_banc.sh 3 locod
# Reglages : BOARD_IP, WIN_STAGE, FPGA_BIN, LOCOD_BIN (defauts : fichiers "fpga 2.bin" et "locod-cpu 2" dans Telechargements)
# Le mot de passe de la carte est demande 3 fois (envoi, lancement, recuperation).
set -e
N=${1:-3}
BOARD_IP=${BOARD_IP:-192.168.0.10}
WIN_STAGE=${WIN_STAGE:-/mnt/c/Users/hugop/balle_carte}
FPGA_BIN=${FPGA_BIN:-/mnt/c/Users/hugop/Downloads/fpga 2.bin}
LOCOD_BIN=${LOCOD_BIN:-/mnt/c/Users/hugop/Downloads/locod-cpu 2}
cd "$(dirname "$0")"
etape() { echo ""; echo "=== $1"; }

etape "1/6 donnees ($N images) et reference PyTorch"
[ -f "$FPGA_BIN" ] && [ -f "$LOCOD_BIN" ] || { echo "fichiers introuvables : $FPGA_BIN / $LOCOD_BIN"; exit 1; }
python3 -c "import torch, compressai" 2>/dev/null || { echo "torch / compressai introuvables : lance d'abord  source ~/venv-cai/bin/activate"; exit 1; }
if [ ! -f board_data/images.bin ] || [ "$(wc -c < board_data/images.bin)" -lt $((N * 12288)) ]; then
  python3 export_for_board.py "$N" 3 board_data
fi
python3 ref_locod.py "$N"

etape "2/6 preparation du dossier d'echange ($WIN_STAGE)"
mkdir -p "$WIN_STAGE"
rm -f "$WIN_STAGE"/img*.png "$WIN_STAGE"/lat_all.bin "$WIN_STAGE"/resultats_locod.txt
cp "$FPGA_BIN" "$WIN_STAGE/fpga2.bin"
cp "$LOCOD_BIN" "$WIN_STAGE/locod2"
cp board_run_locod.sh "$WIN_STAGE/"
for k in $(seq 0 $((N - 1))); do cp board_data/png/img$k.png "$WIN_STAGE/"; done

etape "3/6 envoi sur la carte ($BOARD_IP)"
( cd "$WIN_STAGE" && scp.exe fpga2.bin locod2 board_run_locod.sh img*.png root@"$BOARD_IP":/home/root/ )

etape "4/6 chargement du FPGA et encodage sur la carte ($N images)"
# pas de tube cote Windows : sinon le mot de passe et la progression ne s'affichent pas
ssh.exe root@"$BOARD_IP" "cd /home/root && sh board_run_locod.sh $N"

etape "5/6 recuperation des resultats"
( cd "$WIN_STAGE" && scp.exe root@"$BOARD_IP":/home/root/lat_all.bin root@"$BOARD_IP":/home/root/resultats_locod.txt . )
mkdir -p locod_data
cp "$WIN_STAGE/lat_all.bin" "$WIN_STAGE/resultats_locod.txt" locod_data/

etape "6/6 comparaison avec PyTorch"
python3 compare_locod.py locod_data/lat_all.bin board_data/ref_y.bin locod_data/resultats_locod.txt | tee locod_data/comparaison_locod.txt
