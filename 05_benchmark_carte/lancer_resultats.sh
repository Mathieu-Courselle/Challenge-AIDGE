#!/bin/bash
# Lance le codec balle.c sur la carte (poids int8 QAT, 2 fils) et affiche, a la fin, le tableau des metriques du concours :
# duree de compression, taux de compression, PSNR, SSIM, PSNR x SSIM, parametres et memoire du modele.
# A lancer depuis Debian, dans 05_benchmark_carte, venv-cai actif :
#   source ~/venv-cai/bin/activate
#   bash lancer_resultats.sh [N=50]
# Le mot de passe de la carte est demande plusieurs fois (envoi, lancement, recuperation).
# Reglages possibles : DATA (defaut board_data_qat), INT8 (1), THREADS (2) ; voir lancer_banc.sh.
N=${1:-50}
cd "$(dirname "$0")"
DATA=${DATA:-board_data_qat} INT8=${INT8:-1} THREADS=${THREADS:-2} bash lancer_banc.sh "$N"
echo ""
echo "######################## TABLEAU FINAL ########################"
sed -n '/==== RESULTATS/,/^=\{80,\}$/p' resultats_banc.txt
