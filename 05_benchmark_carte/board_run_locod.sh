#!/bin/sh
# Execute sur la carte (envoye par lancer_locod.sh) : charge le FPGA puis encode N images avec locod2, en chronometrant chacune.
N=${1:-3}
cd /home/root
chmod +x locod2
fpgautil -b fpga2.bin 2>&1 | tee fpga_load.txt
grep -q "successfully" fpga_load.txt || { echo "ECHEC du chargement du FPGA (voir ci-dessus)"; exit 1; }
rm -f lat_all.bin resultats_locod.txt
i=0
while [ $i -lt $N ]; do
  echo "image $((i+1))/$N en cours (peut durer plusieurs minutes) ..."
  { time ./locod2 img$i.png lat_$i.bin > /dev/null ; } 2>&1 | grep real | tee -a resultats_locod.txt
  cat lat_$i.bin >> lat_all.bin
  i=$((i+1))
done
echo "termine : $N images"
