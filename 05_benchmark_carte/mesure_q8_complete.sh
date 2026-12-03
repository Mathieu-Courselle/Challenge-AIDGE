#!/bin/bash
# Mesure balle.c qualite 8 (score = definition des organisateurs : produit des moyennes, SSIM gaussien) (int8 par canal) sur TOUTES les images de test, sur la carte, puis donne le verdict.
# A lancer depuis Debian, dans 05_benchmark_carte, venv-cai actif, carte allumee (192.168.0.10) :
#   source ~/venv-cai/bin/activate
#   bash mesure_q8_complete.sh            toutes les images de ~/DataSet/test (environ 1248 : 25 a 30 min)
#   bash mesure_q8_complete.sh 400        seulement 400 images (essai)
# Variables : RACINE (defaut ~/DataSet), SEUIL_QAT (defaut 35.3), BOARD_IP, WIN_STAGE (voir lancer_banc.sh)
# Le mot de passe de la carte est demande 3 fois. Ne pas mettre le PC en veille pendant la mesure.
# Resultats archives dans ../modeles/q8_complet/ (a ajouter ensuite a git).
set -e
set -o pipefail
cd "$(dirname "$0")"
RACINE=${RACINE:-$HOME/DataSet}
SEUIL_QAT=${SEUIL_QAT:-35.3}
NTEST=$(find "$RACINE/test" -name '*.png' | wc -l)
[ "$NTEST" -gt 0 ] || { echo "aucune image dans $RACINE/test (RACINE=... pour changer)"; exit 1; }
N=${1:-$NTEST}
[ "$N" -le "$NTEST" ] || N=$NTEST
echo "mesure sur $N images de test (sur $NTEST disponibles) | duree estimee : environ $((N * 13 / 10 / 60)) min sur la carte"
python3 -c "import torch, compressai" 2>/dev/null || { echo "venv-cai non actif : source ~/venv-cai/bin/activate"; exit 1; }
# les donnees sont recreees a chaque fois : calibration sur train/, images de test/
rm -rf board_data_q8_full
# "script" donne un vrai terminal a la commande : les demandes de mot de passe de la carte s'affichent (avec un tube vers tee, elles restent invisibles)
script -qefc "QUAL=8 INT8=1 DATA=board_data_q8_full THREADS=2 PROFILE=1 RACINE='$RACINE' bash lancer_banc.sh '$N'" mesure_q8_complete.log

R=resultats_banc.txt
[ -f "$R" ] || { echo "resultats_banc.txt absent : la mesure a echoue (voir mesure_q8_complete.log)"; exit 1; }
champ() { grep -m1 "^$1" "$R" | cut -c34-47 | tr -d ' '; }
DUREE=$(champ "Duree de compression (moyenne)" | tr -d 's')
DMAX=$(champ "Duree de compression (maximum)" | tr -d 's')
TAUX=$(champ "Taux de compression" | tr -d '%')
SCORE=$(champ "SCORE OFFICIEL PSNR x SSIM")        # produit des moyennes, PSNR par canal, SSIM gaussien (definition des organisateurs)
VAR=$(champ "Variante : PSNR global x SSIM")
[ -n "$SCORE" ] || { echo "ligne SCORE OFFICIEL absente : balle.c n'est pas a jour (v43 ou plus) ; voir $R"; exit 1; }
PIRE=$(python3 -c "print(min($SCORE,$VAR))")
ARCH=../modeles/q8_complet
mkdir -p "$ARCH"
cp resultats_banc.txt comparaison.txt board.csv mesure_q8_complete.log "$ARCH"/ 2>/dev/null || true
echo ""
echo "================ VERDICT ($N images de test, carte) ================"
printf "Duree de compression : %s s en moyenne (max %s s)   seuil Legendaire < 0.5 s : %s\n" "$DUREE" "$DMAX" "$(python3 -c "print('OK' if $DMAX<0.5 else 'NON')")"
printf "Taux de compression  : %s %%                          seuil Legendaire < 30 %%  : %s\n" "$TAUX" "$(python3 -c "print('OK' if $TAUX<30 else 'NON')")"
printf "SCORE OFFICIEL PSNR x SSIM : %s (variante PSNR global : %s)   seuil Legendaire > 35 : %s\n" "$SCORE" "$VAR" "$(python3 -c "print('OK' if $PIRE>35 else 'NON')")"
python3 - <<PY
p = $PIRE; s = $SEUIL_QAT
if p > s:
    print("=> marge suffisante (%.2f > %.1f) : pas besoin d'affinage QAT." % (p, s))
elif p > 35:
    print("=> Legendaire mais marge faible (%.2f <= %.1f) : un affinage QAT a la qualite 8 est recommande." % (p, s))
else:
    print("=> sous 35 (%.2f) : affinage QAT necessaire." % p)
PY
echo "Archive : $ARCH/   (git add -f modeles/q8_complet && git commit && git push)"
