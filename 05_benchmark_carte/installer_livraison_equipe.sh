#!/bin/bash
# Range la livraison de l'equipe (codeur q8 elague a 128 canaux) dans le depot : modeles/equipe_q8n128/
# A lancer depuis 05_benchmark_carte (Debian). Les dossiers D: ne sont pas lisibles depuis WSL : copier d'abord le dossier de livraison
# (aidge_locod_q8n128, celui qui contient sol/, canaux_latents.json, README.md) et les deux binaires dans C:\Users\hugop\Downloads.
#   bash installer_livraison_equipe.sh LIVRAISON FPGA_BIN LOCOD_BIN
#   ex : bash installer_livraison_equipe.sh /mnt/c/Users/hugop/Downloads/aidge_locod_q8n128 "/mnt/c/Users/hugop/Downloads/fpga 8.bin" "/mnt/c/Users/hugop/Downloads/locod-cpu 13"
# Variante sans D: : le dossier 03_livraison_equipe de ARCHIVE_DEEPGREEN_2026-12-03 (Downloads) est accepte tel quel ; ses binaires sont dans binaires/.
# Si un dossier sol/ de l'equipe contient aussi evaluer_latents_q8.py (version du 03/12), il est copie avec le reste.
# Les gros fichiers (binaires, checkpoints) restent hors de git (.gitignore) ; les JSON, README et resultats sont suivis.
set -e
cd "$(dirname "$0")"
[ $# -eq 3 ] || { sed -n 2,8p "$0"; exit 1; }
SRC=$1; FPGA=$2; LOCOD=$3
DST=../modeles/equipe_q8n128
[ -f "$SRC/canaux_latents.json" ] && [ -d "$SRC/sol" ] || { echo "$SRC : pas un dossier de livraison (canaux_latents.json et sol/ attendus)"; exit 1; }
[ -f "$FPGA" ] && [ -f "$LOCOD" ] || { echo "binaires introuvables : $FPGA / $LOCOD"; exit 1; }
mkdir -p "$DST/binaires" "$DST/sol" "$DST/resultats"
cp "$SRC/canaux_latents.json" "$DST/"
if [ -f "$SRC/README.md" ]; then cp "$SRC/README.md" "$DST/README_equipe.md"; elif [ -f "$SRC/README_equipe.md" ]; then cp "$SRC/README_equipe.md" "$DST/README_equipe.md"; fi
[ -f "$SRC/quantif_resultats.json" ] && cp "$SRC/quantif_resultats.json" "$DST/"
cp "$SRC"/sol/* "$DST/sol/"
cp "$FPGA" "$DST/binaires/$(basename "$FPGA" | tr ' ' '_')"
cp "$LOCOD" "$DST/binaires/$(basename "$LOCOD" | tr ' ' '_')"
cp lit_pth.py "$DST/sol/" 2>/dev/null || true
GI=../.gitignore
for l in "modeles/equipe_q8n128/binaires/" "modeles/equipe_q8n128/sol/*.pth.tar" "05_benchmark_carte/rans_enc_carte" "05_benchmark_carte/rans_enc_pc" "05_benchmark_carte/locod_data/*.bin"; do
  grep -qxF "$l" "$GI" 2>/dev/null || echo "$l" >> "$GI"
done
echo "installe dans $DST :"; ls -R "$DST" | head -30
for f in sol/modele_q8n128.pth.tar sol/modele_q8.py canaux_latents.json; do [ -f "$DST/$f" ] || { echo "MANQUE : $DST/$f"; exit 1; }; done
echo ""; echo "Livraison installee. Mesure : cd 05_benchmark_carte && source ~/venv-cai/bin/activate && bash mesure_locod_complete.sh 200"
