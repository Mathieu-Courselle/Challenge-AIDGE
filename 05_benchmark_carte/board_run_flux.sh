#!/bin/sh
# Execute sur la carte (envoye par lancer_flux.sh) : charge le FPGA, puis
#   1) une image seule (diagnostic complet A a E),
#   2) le mode flux sur N images, 2 passages pour chaque valeur de PART_CPU de la liste (defaut = variable non definie).
N=${1:-20}
PARTS=${2:-defaut}
cd /home/root
chmod +x locod9
fpgautil -b fpga5.bin 2>&1 | tee fpga_load.txt
grep -q "successfully" fpga_load.txt || { echo "ECHEC du chargement du FPGA (voir ci-dessus)"; exit 1; }
LISTE=""; i=0
while [ $i -lt $N ]; do LISTE="$LISTE img4_$i.png"; i=$((i+1)); done
rm -f latents.bin latents_flux.bin flux_resultats.txt flux_diag.txt
echo "=== une image seule (img4_0.png)"
./locod9 img4_0.png > sortie_une.txt 2>&1
grep -vE '^(start_accelerator|wait_accelerator|cp_result|cp_param|init_|deinit_)' sortie_une.txt | grep -v '^$' > flux_diag.txt
grep -E '^[A-E]\.|identiques|Verification|ERREUR' sortie_une.txt
: > flux_resultats.txt
for p in $PARTS; do
  for r in 1 2; do
    echo "=== flux de $N images, PART_CPU=$p, passage $r"
    if [ "$p" = "defaut" ]; then ./locod9 --flux $LISTE > sortie_flux.txt 2>&1; else PART_CPU=$p ./locod9 --flux $LISTE > sortie_flux.txt 2>&1; fi
    grep -vE '^(start_accelerator|wait_accelerator|cp_result|cp_param|init_|deinit_)' sortie_flux.txt | grep -v '^$' >> flux_resultats.txt
    grep -E 'flux de|identiques|ERREUR|impossible' sortie_flux.txt
  done
done
ls -l latents_flux.bin
echo "termine"
