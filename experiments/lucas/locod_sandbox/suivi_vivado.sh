#!/usr/bin/env bash
# Affiche en direct l'avancement de l'installation de Vivado (Ctrl+C pour quitter :
# ca n'arrete PAS l'installation, seulement l'affichage).
LOG=~/vivado_install.log
while true; do
  L=$(tr '\r' '\n' < "$LOG" | grep -o -E '(Downloading|Extracting|Installing)[^|/\-]*\([^)]*\)[^|/\]*' | tail -1)
  F=$(grep -E 'FIN_CODE|ERROR' "$LOG" | tail -1)
  T=$(du -sh /tools/Xilinx 2>/dev/null | cut -f1)
  printf '\r\033[K%s  %s | sur le disque : %s' "$(date +%H:%M:%S)" "${L:-demarrage...}" "$T"
  if grep -q FIN_CODE "$LOG"; then echo; echo "Termine : $F"; break; fi
  sleep 3
done
