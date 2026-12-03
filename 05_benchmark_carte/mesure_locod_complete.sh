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
# Resultats archives dans modeles/equipe_q8n128/resultats/ (livraison de l equipe) ou ../modeles/chaine_equipe_complet/ ; a ajouter ensuite a git.
set -e
set -o pipefail
cd "$(dirname "$0")"
RACINE=${RACINE:-$HOME/DataSet}
BOARD_IP=${BOARD_IP:-192.168.0.10}
WIN_STAGE=${WIN_STAGE:-/mnt/c/Users/hugop/balle_carte}
# livraison de l'equipe installee par installer_livraison_equipe.sh : binaires les plus recents, modele affine, decodeur au sol, canaux actifs
LIV=${LIV:-../modeles/equipe_q8n128}
if [ -d "$LIV/binaires" ]; then
  FPGA_BIN=${FPGA_BIN:-$(ls -v "$LIV"/binaires/fpga*.bin 2>/dev/null | tail -1)}
  LOCOD_BIN=${LOCOD_BIN:-$(ls -v "$LIV"/binaires/locod-cpu* 2>/dev/null | tail -1)}
fi
FPGA_BIN=${FPGA_BIN:-/mnt/c/Users/hugop/Downloads/fpga 8.bin}
LOCOD_BIN=${LOCOD_BIN:-/mnt/c/Users/hugop/Downloads/locod-cpu 13}
if [ -f "$LIV/sol/modele_q8n128.pth.tar" ]; then          # modele affine de l'equipe : lu par metriques_locod.py et export_tables.py
  export CKPT=$PWD/$LIV/sol/modele_q8n128.pth.tar CANAUX=$PWD/$LIV/canaux_latents.json
  [ -f "$LIV/sol/decodeur_sol_q8n128.pth.tar" ] && export DECODEUR=$PWD/$LIV/sol/decodeur_sol_q8n128.pth.tar
  SOURCE_TABLES=$CKPT; MODELE_TXT="modele affine q8n128$([ -n "$DECODEUR" ] && echo ' + decodeur au sol')"
else
  [ "${ALLOW_ORIGINAL:-0}" = 1 ] || { echo "ARRET : livraison de l'equipe non installee ($LIV/sol/modele_q8n128.pth.tar absent). Les latents des binaires 13/8 ne se mesurent PAS avec le modele CompressAI d'origine."; echo "Lancer d'abord installer_livraison_equipe.sh (ALLOW_ORIGINAL=1 pour forcer l'ancien modele q8)."; exit 1; }
  SOURCE_TABLES=../modeles/q8/weights.bin; MODELE_TXT="CompressAI q8 d'origine"
fi
PARTS=${PARTS:-defaut}
NTEST=$(find "$RACINE/test" -name '*.png' 2>/dev/null | wc -l)
[ "$NTEST" -gt 0 ] || { echo "aucune image dans $RACINE/test (RACINE=... pour changer)"; exit 1; }
N=${1:-$NTEST}; [ "$N" -le "$NTEST" ] || N=$NTEST
etape() { echo ""; echo "=== $1"; }
python3 -c "import torch, compressai" 2>/dev/null || { echo "venv-cai non actif : source ~/venv-cai/bin/activate"; exit 1; }
[ -f "$FPGA_BIN" ] && [ -f "$LOCOD_BIN" ] || { echo "fichiers introuvables : $FPGA_BIN / $LOCOD_BIN"; exit 1; }
echo "chaine de l'equipe : $(basename "$LOCOD_BIN") + $(basename "$FPGA_BIN") | $N images de test (sur $NTEST) | metriques avec : $MODELE_TXT"

etape "1/8 choix de $N images du dataset (PNG 64x64)"
rm -rf board_data/png4
python3 prep_locod4.py "$N" "$RACINE/test" | tail -2
NPNG=$(ls board_data/png4/img4_*.png 2>/dev/null | wc -l)
[ "$NPNG" -eq "$N" ] || { echo "prep_locod4.py a prepare $NPNG images au lieu de $N : le script ne gere pas ce nombre (voir prep_locod4.py)"; exit 1; }

etape "2/8 dossier d'echange ($WIN_STAGE)"
mkdir -p "$WIN_STAGE"
rm -f "$WIN_STAGE"/img4_*.png "$WIN_STAGE"/latents_flux.bin "$WIN_STAGE"/flux_resultats.txt "$WIN_STAGE"/flux_diag.txt "$WIN_STAGE"/octets_flux.bin "$WIN_STAGE"/rans_resultats.txt
rm -f locod_data/octets_flux.bin locod_data/symboles_flux.bin locod_data/rans_resultats.txt   # resultats rANS d'un essai precedent
cp "$FPGA_BIN" "$WIN_STAGE/fpga5.bin"
cp "$LOCOD_BIN" "$WIN_STAGE/locod9"
cp board_run_flux.sh "$WIN_STAGE/"
cp board_data/png4/img4_*.png "$WIN_STAGE/"

etape "3/8 envoi sur la carte ($BOARD_IP)"
( cd "$WIN_STAGE" && scp.exe fpga5.bin locod9 board_run_flux.sh img4_*.png root@"$BOARD_IP":/home/root/ )

etape "4/8 chargement du FPGA, une image seule puis flux de $N images"
ssh.exe root@"$BOARD_IP" "cd /home/root && sh board_run_flux.sh $N '$PARTS'"

etape "5/8 recuperation des resultats"
( cd "$WIN_STAGE" && scp.exe root@"$BOARD_IP":/home/root/latents_flux.bin root@"$BOARD_IP":/home/root/flux_resultats.txt root@"$BOARD_IP":/home/root/flux_diag.txt . )
mkdir -p locod_data
cp "$WIN_STAGE/latents_flux.bin" "$WIN_STAGE/flux_resultats.txt" "$WIN_STAGE/flux_diag.txt" locod_data/

etape "6/8 canaux actifs, tables du modele et compilation du codeur rANS (rans_enc.c)"
[ -f "$SOURCE_TABLES" ] || { echo "$SOURCE_TABLES introuvable (installer_livraison_equipe.sh ou git pull ?)"; exit 1; }
if [ -n "$CANAUX" ]; then CANAUX_TABLES=$CANAUX
else SEUL_CANAUX=1 python3 metriques_locod.py "$N" 2>&1 | grep -v Warning | tail -1; CANAUX_TABLES=locod_data/canaux_actifs.txt; fi
python3 export_tables.py "$SOURCE_TABLES" "$CANAUX_TABLES" locod_data/tables_q8.bin
docker run --rm -v "$PWD":/workdir sdk_pynqz2 bash -c '. /opt/petalinux-sdk/environment-setup-* && $CC -O3 -std=gnu11 rans_enc.c -o rans_enc_carte -lm'
gcc -O2 -std=gnu11 rans_enc.c -o rans_enc_pc -lm
python3 test_rans.py ./rans_enc_pc | tail -1

etape "7/8 codage rANS sur la carte, puis relecture des octets sur PC"
cp rans_enc_carte "$WIN_STAGE/rans_enc"; cp locod_data/tables_q8.bin "$WIN_STAGE/"
( cd "$WIN_STAGE" && scp.exe rans_enc tables_q8.bin root@"$BOARD_IP":/home/root/ )
ssh.exe root@"$BOARD_IP" "cd /home/root && chmod +x rans_enc && ./rans_enc enc tables_q8.bin latents_flux.bin $N octets_flux.bin > rans_resultats.txt && cat rans_resultats.txt"
( cd "$WIN_STAGE" && scp.exe root@"$BOARD_IP":/home/root/octets_flux.bin root@"$BOARD_IP":/home/root/rans_resultats.txt . )
cp "$WIN_STAGE/octets_flux.bin" "$WIN_STAGE/rans_resultats.txt" locod_data/
./rans_enc_pc dec locod_data/tables_q8.bin locod_data/octets_flux.bin "$N" locod_data/symboles_flux.bin

etape "8/8 metriques du concours sur $N images (PC : octets rANS de la carte, decodage g_s, PSNR, SSIM)"
python3 metriques_locod.py "$N" 2>&1 | grep -v Warning | tee locod_data/metriques_complet.txt

R=locod_data/metriques_complet.txt
champ() { grep -m1 "^$1" "$R" | cut -c42-57 | tr -d ' '; }
DUREE=$(champ "Duree de compression (flux + rANS)" | tr -d 's'); DUREE_TXT="encodeur + rANS sur la carte"
[ -n "$DUREE" ] || { DUREE=$(champ "Duree de compression (flux," | tr -d 's'); DUREE_TXT="encodeur seul"; }
TAUX=$(champ "Taux de compression" | tr -d '%')
SCORE=$(champ "SCORE OFFICIEL PSNR x SSIM"); VAR=$(champ "Variante : PSNR global x SSIM")
[ -n "$TAUX" ] && [ -n "$SCORE" ] && [ -n "$VAR" ] || { echo "tableau illisible ou metriques_locod.py pas a jour (v43) : voir $R"; exit 1; }
PIRE=$(python3 -c "print(min($SCORE,$VAR))")
ARCH=$( [ -d "$LIV" ] && echo "$LIV/resultats/$(basename "$LOCOD_BIN" | tr -d " ")_$(basename "$FPGA_BIN" .bin | tr -d " ")" || echo ../modeles/chaine_equipe_complet )
mkdir -p "$ARCH"
cp locod_data/flux_resultats.txt locod_data/flux_diag.txt locod_data/metriques_complet.txt locod_data/rans_resultats.txt locod_data/canaux_actifs.txt "$ARCH"/
echo "$(basename "$LOCOD_BIN") + $(basename "$FPGA_BIN") | $N images" > "$ARCH"/configuration.txt
echo ""
echo "================ VERDICT : chaine de l'equipe ($N images de test, carte) ================"
if [ -n "$DUREE" ]; then
  printf "Duree de compression : %s s par image (flux, $DUREE_TXT)   seuil Legendaire < 0.5 s : %s\n" "$DUREE" "$(python3 -c "print('OK' if $DUREE<0.5 else 'NON')")"
else echo "Duree de compression : non lue (voir $R et locod_data/flux_resultats.txt)"; fi
printf "Taux de compression  : %s %%                                  seuil Legendaire < 30 %%  : %s\n" "$TAUX" "$(python3 -c "print('OK' if $TAUX<30 else 'NON')")"
printf "SCORE OFFICIEL PSNR x SSIM : %s (variante PSNR global : %s)   seuil Legendaire > 35 : %s\n" "$SCORE" "$VAR" "$(python3 -c "print('OK' if $PIRE>35 else 'NON')")"
python3 -c "
p=$PIRE
print('Niveau qualite :', 'Legendaire' if p>35 else 'Or' if p>30 else 'Argent' if p>20 else 'Bronze' if p>15 else 'aucun')"
echo "Archive : $ARCH/   (git add -f $ARCH && git commit && git push)"

# controle croise : script d'evaluation des camarades (meme modele, meme decodeur au sol), images dans l'ordre numerique de la carte
if [ -f "$LIV/sol/evaluer_latents_q8.py" ] && [ -n "$CKPT" ]; then
  etape "controle croise avec evaluer_latents_q8.py (script des camarades)"
  ( HERE=$PWD; cd "$LIV/sol" && python3 evaluer_latents_q8.py "$HERE/locod_data/latents_flux.bin" "$CANAUX" $(ls -v "$HERE"/board_data/png4/img4_*.png) --ckpt "$CKPT" ${DECODEUR:+--decodeur "$DECODEUR"} 2>&1 | grep -v Warning ) | tee "$ARCH/evaluer_equipe.txt" || echo "evaluer_latents_q8.py a echoue (voir ci-dessus) : la mesure principale reste valable"
fi
