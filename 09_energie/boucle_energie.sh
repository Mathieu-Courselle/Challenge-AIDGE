#!/bin/sh
# A lancer SUR LA CARTE (apres avoir charge le bitstream) pour avoir une puissance stable sur le wattmetre.
# Usage : sh boucle_energie.sh [duree_secondes=60] [programme=./locod4] [image=test64.png]
# Lis la puissance du wattmetre apres 10 s de boucle. Le programme enchaine A, B, C, D : voir README.
D=${1:-60}
P=${2:-./locod4}
I=${3:-test64.png}
echo "boucle de $D s avec $P $I (Ctrl-C pour arreter)"
n=0
t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt "$D" ]; do
  $P "$I" /tmp/lat_energie.bin > /dev/null
  n=$((n+1))
done
echo "$n executions en $D s"
