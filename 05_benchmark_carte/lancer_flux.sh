#!/bin/bash
# Teste locod-cpu 9 + fpga 5.bin en mode flux (plusieurs images enchainees, FPGA en continu) sur N images du dataset :
# vitesse (temps par image) et qualite (latents de la carte contre PyTorch).
# A lancer depuis Debian, dans 05_benchmark_carte, venv-cai actif :
#   source ~/venv-cai/bin/activate
#   bash lancer_flux.sh 20          (20 images ; 50 pour une mesure plus stable)
# Reglages : BOARD_IP, WIN_STAGE, FPGA_BIN, LOCOD_BIN (defauts : "fpga 5.bin" et "locod-cpu 10" dans Telechargements)
# Le mot de passe de la carte est demande 3 fois (envoi, lancement, recuperation).
set -e
N=${1:-20}
BOARD_IP=${BOARD_IP:-192.168.0.10}
WIN_STAGE=${WIN_STAGE:-/mnt/c/Users/hugop/balle_carte}
FPGA_BIN=${FPGA_BIN:-/mnt/c/Users/hugop/Downloads/fpga 5.bin}
LOCOD_BIN=${LOCOD_BIN:-/mnt/c/Users/hugop/Downloads/locod-cpu 10}
PARTS=${PARTS:-defaut}      # valeurs de PART_CPU a essayer, separees par des espaces ("defaut" = variable non definie), ex. PARTS="defaut 0.35 35"
cd "$(dirname "$0")"
etape() { echo ""; echo "=== $1"; }

etape "1/6 choix de $N images du dataset (PNG 64x64)"
[ -f "$FPGA_BIN" ] && [ -f "$LOCOD_BIN" ] || { echo "fichiers introuvables : $FPGA_BIN / $LOCOD_BIN"; exit 1; }
python3 prep_locod4.py "$N" | tail -2

etape "2/6 dossier d'echange ($WIN_STAGE)"
mkdir -p "$WIN_STAGE"
rm -f "$WIN_STAGE"/img4_*.png "$WIN_STAGE"/latents_flux.bin "$WIN_STAGE"/flux_resultats.txt "$WIN_STAGE"/flux_diag.txt
cp "$FPGA_BIN" "$WIN_STAGE/fpga5.bin"
cp "$LOCOD_BIN" "$WIN_STAGE/locod9"
cp board_run_flux.sh "$WIN_STAGE/"
cp board_data/png4/img4_*.png "$WIN_STAGE/"

etape "3/6 envoi sur la carte ($BOARD_IP)"
( cd "$WIN_STAGE" && scp.exe fpga5.bin locod9 board_run_flux.sh img4_*.png root@"$BOARD_IP":/home/root/ )

etape "4/6 chargement du FPGA, une image seule puis flux de $N images (PART_CPU : $PARTS)"
ssh.exe root@"$BOARD_IP" "cd /home/root && sh board_run_flux.sh $N '$PARTS'"

etape "5/6 recuperation des resultats"
( cd "$WIN_STAGE" && scp.exe root@"$BOARD_IP":/home/root/latents_flux.bin root@"$BOARD_IP":/home/root/flux_resultats.txt root@"$BOARD_IP":/home/root/flux_diag.txt . )
mkdir -p locod_data
cp "$WIN_STAGE/latents_flux.bin" "$WIN_STAGE/flux_resultats.txt" "$WIN_STAGE/flux_diag.txt" locod_data/

etape "6/6 qualite : latents de la carte contre PyTorch ($N images)"
python3 visuel_locod_multi.py "$N" locod_data/latents_flux.bin locod_data/planche_flux.png 2>&1 | grep -v Warning | tee locod_data/comparaison_flux.txt
echo ""
echo "termine : temps dans locod_data/flux_resultats.txt, qualite dans locod_data/comparaison_flux.txt"
