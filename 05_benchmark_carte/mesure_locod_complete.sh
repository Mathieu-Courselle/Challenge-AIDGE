#!/bin/bash
# Mesure la chaine de l'equipe (locod-cpu + FPGA, mode flux) sur TOUT le dataset de test, sur la carte, puis donne le verdict.
# A lancer depuis Debian, dans 05_benchmark_carte, venv-cai actif, carte allumee (192.168.0.10) :
#   source ~/venv-cai/bin/activate
#   bash mesure_locod_complete.sh            toutes les images de ~/DataSet/test (environ 1248)
#   bash mesure_locod_complete.sh 200        seulement 200 images (essai)
# Reglages (variables d'environnement) : RACINE (defaut ~/DataSet), FPGA_BIN, LOCOD_BIN (defauts : "fpga 5.bin" et "locod-cpu 10"
#   dans C:\Users\hugop\Downloads), PARTS (voir lancer_flux.sh), BOARD_IP, WIN_STAGE.
#   Ex. pour une version plus recente :  FPGA_BIN="/mnt/c/Users/hugop/Downloads/fpga 6.bin" LOCOD_BIN="/mnt/c/Users/hugop/Downloads/locod-cpu 11" bash mesure_locod_complete.sh
# Chaine mesuree : encodeur g_a sur la carte (FPGA + CPU) ; taux, PSNR et SSIM calcules sur PC a partir des latents rendus par la carte
#   (codeur entropique CompressAI, decodeur g_s PyTorch), comme metriques_locod.py. Le mot de passe de la carte est demande 3 fois.
# Resultats archives dans ../modeles/chaine_equipe_complet/ (a ajouter ensuite a git).
set -e
set -o pipefail
cd "$(dirname "$0")"
RACINE=${RACINE:-$HOME/DataSet}
BOARD_IP=${BOARD_IP:-192.168.0.10}
WIN_STAGE=${WIN_STAGE:-/mnt/c/Users/hugop/balle_carte}
FPGA_BIN=${FPGA_BIN:-/mnt/c/Users/hugop/Downloads/fpga 5.bin}
LOCOD_BIN=${LOCOD_BIN:-/mnt/c/Users/hugop/Downloads/locod-cpu 10}
PARTS=${PARTS:-defaut}
NTEST=$(find "$RACINE/test" -name '*.png' 2>/dev/null | wc -l)
[ "$NTEST" -gt 0 ] || { echo "aucune image dans $RACINE/test (RACINE=... pour changer)"; exit 1; }
N=${1:-$NTEST}; [ "$N" -le "$NTEST" ] || N=$NTEST
etape() { echo ""; echo "=== $1"; }
python3 -c "import torch, compressai" 2>/dev/null || { echo "venv-cai non actif : source ~/venv-cai/bin/activate"; exit 1; }
[ -f "$FPGA_BIN" ] && [ -f "$LOCOD_BIN" ] || { echo "fichiers introuvables : $FPGA_BIN / $LOCOD_BIN"; exit 1; }
echo "chaine de l'equipe : $(basename "$LOCOD_BIN") + $(basename "$FPGA_BIN") | $N images de test (sur $NTEST)"

etape "1/6 choix de $N images du dataset (PNG 64x64)"
rm -rf board_data/png4
python3 prep_locod4.py "$N" "$RACINE/test" | tail -2
NPNG=$(ls board_data/png4/img4_*.png 2>/dev/null | wc -l)
[ "$NPNG" -eq "$N" ] || { echo "prep_locod4.py a prepare $NPNG images au lieu de $N : le script ne gere pas ce nombre (voir prep_locod4.py)"; exit 1; }

etape "2/6 dossier d'echange ($WIN_STAGE)"
mkdir -p "$WIN_STAGE"
rm -f "$WIN_STAGE"/img4_*.png "$WIN_STAGE"/latents_flux.bin "$WIN_STAGE"/flux_resultats.txt "$WIN_STAGE"/flux_diag.txt
cp "$FPGA_BIN" "$WIN_STAGE/fpga5.bin"
cp "$LOCOD_BIN" "$WIN_STAGE/locod9"
cp board_run_flux.sh "$WIN_STAGE/"
cp board_data/png4/img4_*.png "$WIN_STAGE/"

etape "3/6 envoi sur la carte ($BOARD_IP)"
( cd "$WIN_STAGE" && scp.exe fpga5.bin locod9 board_run_flux.sh img4_*.png root@"$BOARD_IP":/home/root/ )

etape "4/6 chargement du FPGA, une image seule puis flux de $N images"
ssh.exe root@"$BOARD_IP" "cd /home/root && sh board_run_flux.sh $N '$PARTS'"

etape "5/6 recuperation des resultats"
( cd "$WIN_STAGE" && scp.exe root@"$BOARD_IP":/home/root/latents_flux.bin root@"$BOARD_IP":/home/root/flux_resultats.txt root@"$BOARD_IP":/home/root/flux_diag.txt . )
mkdir -p locod_data
cp "$WIN_STAGE/latents_flux.bin" "$WIN_STAGE/flux_resultats.txt" "$WIN_STAGE/flux_diag.txt" locod_data/

etape "6/6 metriques du concours sur $N images (PC : codage, decodage g_s, PSNR, SSIM)"
python3 metriques_locod.py "$N" 2>&1 | grep -v Warning | tee locod_data/metriques_complet.txt

R=locod_data/metriques_complet.txt
champ() { grep -m1 "^$1" "$R" | cut -c42-57 | tr -d ' '; }
DUREE=$(champ "Duree de compression (flux" | tr -d 's')
TAUX=$(champ "Taux de compression" | tr -d '%')
SCORE=$(champ "SCORE OFFICIEL PSNR x SSIM"); VAR=$(champ "Variante : PSNR global x SSIM")
[ -n "$TAUX" ] && [ -n "$SCORE" ] && [ -n "$VAR" ] || { echo "tableau illisible ou metriques_locod.py pas a jour (v43) : voir $R"; exit 1; }
PIRE=$(python3 -c "print(min($SCORE,$VAR))")
ARCH=../modeles/chaine_equipe_complet
mkdir -p "$ARCH"
cp locod_data/flux_resultats.txt locod_data/flux_diag.txt locod_data/metriques_complet.txt "$ARCH"/
echo "$(basename "$LOCOD_BIN") + $(basename "$FPGA_BIN") | $N images" > "$ARCH"/configuration.txt
echo ""
echo "================ VERDICT : chaine de l'equipe ($N images de test, carte) ================"
if [ -n "$DUREE" ]; then
  printf "Duree de compression : %s s par image (flux, encodeur seul)   seuil Legendaire < 0.5 s : %s\n" "$DUREE" "$(python3 -c "print('OK' if $DUREE<0.5 else 'NON')")"
else echo "Duree de compression : non lue (voir $R et locod_data/flux_resultats.txt)"; fi
printf "Taux de compression  : %s %%                                  seuil Legendaire < 30 %%  : %s\n" "$TAUX" "$(python3 -c "print('OK' if $TAUX<30 else 'NON')")"
printf "SCORE OFFICIEL PSNR x SSIM : %s (variante PSNR global : %s)   seuil Legendaire > 35 : %s\n" "$SCORE" "$VAR" "$(python3 -c "print('OK' if $PIRE>35 else 'NON')")"
python3 -c "
p=$PIRE
print('Niveau qualite :', 'Legendaire' if p>35 else 'Or' if p>30 else 'Argent' if p>20 else 'Bronze' if p>15 else 'aucun')"
echo "Archive : $ARCH/   (git add -f modeles/chaine_equipe_complet && git commit && git push)"
