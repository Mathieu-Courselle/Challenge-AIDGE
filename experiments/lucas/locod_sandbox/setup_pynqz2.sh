#!/usr/bin/env bash
# Ajoute le support PYNQ-Z2 a LoCod (dans ~/aidge_project/LoCod) :
#   1. copie le design Vivado PYNQ-Z2 (pynqz2_port/xilinx/pynqz2) dans locod-fpga
#   2. ajoute la cible pynqz2 a generate_vivado_project.tcl (+ ecriture de fpga.bin)
#   3. construit l'image Docker sdk_pynqz2 (SDK PetaLinux officiel, sinon compilateur de secours)
#   4. ecrit locod_env.sh (remplace les questions interactives de install.sh)
# Idempotent. Usage (dans Ubuntu) : ./setup_pynqz2.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCOD=~/aidge_project/LoCod
XIL=$LOCOD/submodules/locod-fpga/xilinx
# Script d'environnement de Vivado : trouve automatiquement la version installee
VIVADO_SETTINGS="${VIVADO_SETTINGS:-$(ls /tools/Xilinx/*/Vivado/settings64.sh /tools/Xilinx/Vivado/*/settings64.sh 2>/dev/null | sort -V | tail -1)}"

echo "== 1. Design Vivado PYNQ-Z2"
rm -rf "$XIL/pynqz2"
cp -r "$HERE/pynqz2_port/xilinx/pynqz2" "$XIL/pynqz2"
sed -i 's/\r$//' "$XIL"/pynqz2/*.tcl "$XIL"/pynqz2/scripts/*.tcl "$XIL"/pynqz2/src/*.vhd

echo "== 2. Cible pynqz2 dans generate_vivado_project.tcl"
TCL=$XIL/generate_vivado_project.tcl
if ! grep -q 'configure_project_pynqz2' "$TCL"; then
  sed -i 's|^\tenclustra {|\tpynqz2 {\n\t\tsource pynqz2/configure_project_pynqz2.tcl\n\t}\n\tenclustra {|' "$TCL"
fi
# locod.sh copie fpga.bin. Le pilote Linux de la carte (fpgautil / fpga_manager Zynq) attend chaque
# mot de 32 bits a l'envers : synchro 66 55 99 AA au lieu de AA 99 55 66 (constate sur la carte le
# 23/10/2026). write_cfgmem -interface SMAPx32 -disablebitswap produit ce format (et un fpga.prm,
# que locod.sh supprime deja : c'etait sans doute la commande du LoCod d'origine).
sed -i 's|^write_bitstream -force -bin_file fpga.bit$|write_bitstream -force fpga.bit|' "$TCL"   # ancienne version
if ! grep -q 'write_cfgmem' "$TCL"; then
  sed -i 's|^write_bitstream -force fpga.bit$|write_bitstream -force fpga.bit\nwrite_cfgmem -force -format bin -interface SMAPx32 -disablebitswap -loadbit "up 0x0 fpga.bit" fpga.bin|' "$TCL"
fi
# Rapports utiles conserves apres la generation (locod.sh efface le projet Vivado)
if ! grep -q 'rapport_utilisation' "$TCL"; then
  sed -i 's|^write_bitstream -force fpga.bit$|write_bitstream -force fpga.bit\nreport_utilization -file rapport_utilisation.txt\nreport_timing_summary -file rapport_timing.txt|' "$TCL"
fi
grep -n -E 'pynqz2|write_bitstream|write_cfgmem|rapport_' "$TCL"

echo "== 2b. Options LoCod"
# Niveau d'optimisation de Bambu choisi par la variable BAMBU_OPTIM (defaut -O0 = comportement d'origine)
sed -i 's|--data-bus-bitsize=32 -DLOCOD_FPGA -O0"|--data-bus-bitsize=32 -DLOCOD_FPGA ${BAMBU_OPTIM:--O0}"|' "$LOCOD/locod.sh"
grep -n '^BAMBU_OPT=' "$LOCOD/locod.sh"
# Messages de debogage de locod.c coupes (une dizaine de lignes par appel d'accelerateur)
sed -i 's|^#define DEBUG$|// #define DEBUG   (coupe par setup_pynqz2.sh : trop verbeux pour les mesures)|' "$LOCOD/locod-core/src/pynqz2_defs.h"
grep -n 'DEBUG' "$LOCOD/locod-core/src/pynqz2_defs.h"

echo "== 3. Image Docker sdk_pynqz2"
SDK_SH="${SDK_PYNQZ2:-/mnt/c/Users/$USER/Downloads/sdk-pynqz2.sh}"
if [ -f "$SDK_SH" ]; then
  # SDK PetaLinux 2024.1 officiel (cloud Viveris)
  CTX=$(mktemp -d)
  cp "$SDK_SH" "$CTX/sdk-pynqz2.sh"
  cp "$HERE/pynqz2_port/docker-sdk-official/Dockerfile" "$CTX/"
  docker build -q -t sdk_pynqz2 "$CTX"
  rm -rf "$CTX"
else
  # Secours : compilateur croise Ubuntu, executable statique
  echo "   (sdk-pynqz2.sh absent : image de secours)"
  docker build -q -t sdk_pynqz2 "$HERE/pynqz2_port/docker-sdk"
fi

echo "== 4. locod_env.sh"
cat > "$LOCOD/locod_env.sh" <<ENV
#!/bin/bash
export PANDA_DOCKER_IMG=locod-panda
source $VIVADO_SETTINGS
export SDK_PYNQZ2_DOCKER_IMG=sdk_pynqz2
ENV
cat "$LOCOD/locod_env.sh"
echo "OK : cible pynqz2 prete. Verification : cd $LOCOD && ./locod.sh --check -t pynqz2"
