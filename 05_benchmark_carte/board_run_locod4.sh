#!/bin/sh
# Execute sur la carte (envoye par lancer_locod4.sh) : charge le FPGA puis encode N images avec locod4, une par une.
N=${1:-6}
cd /home/root
chmod +x locod4
fpgautil -b fpga3.bin 2>&1 | tee fpga_load.txt
grep -q "successfully" fpga_load.txt || { echo "ECHEC du chargement du FPGA (voir ci-dessus)"; exit 1; }
rm -f lat4_all.bin resultats_locod4.txt diag4.txt
i=0
while [ $i -lt $N ]; do
  echo "image $((i+1))/$N en cours ..."
  ./locod4 img4_$i.png lat4_$i.bin > sortie4_$i.txt 2>&1
  { echo "=== image $i"; grep -E '^[A-D]\.|identiques|ecart|Verification' sortie4_$i.txt; } | tee -a resultats_locod4.txt
  if [ $i -eq 0 ]; then grep -vE '^(start_accelerator|wait_accelerator|cp_result|cp_param|init_|deinit_)' sortie4_0.txt | grep -v '^$' > diag4.txt; fi
  cat lat4_$i.bin >> lat4_all.bin
  i=$((i+1))
done
echo "termine : $N images"
