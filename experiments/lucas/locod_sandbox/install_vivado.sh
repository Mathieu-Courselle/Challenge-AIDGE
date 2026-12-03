#!/usr/bin/env bash
# Installe Vivado (edition gratuite, puces Zynq-7000 seulement) dans WSL.
# Teste avec l'installeur 2026.1 (FPGAs_AdaptiveSoCs_Unified_SDI_2026.1_*_Lin64.bin).
# Usage (dans Ubuntu) :
#   ./install_vivado.sh prepare   -> extrait l'installeur (pris dans Telechargements) + dependances
#   ./install_vivado.sh login     -> A FAIRE PAR TOI : tape ton e-mail et mot de passe AMD
#   ./install_vivado.sh install   -> installation dans /tools/Xilinx (accepte les licences AMD)
set -e
DL="${VIVADO_DL:-/mnt/c/Users/$USER/Downloads}"   # dossier Téléchargements Windows
X=~/xinstall                      # installeur extrait
CFG=~/vivado_install_config.txt

case "$1" in
prepare)
  BIN=$(ls -t "$DL"/FPGAs_AdaptiveSoCs_Unified_*_Lin64.bin "$DL"/Xilinx_Unified_*_Lin64.bin 2>/dev/null | head -1)
  [ -n "$BIN" ] || { echo "Installeur introuvable dans $DL"; exit 1; }
  echo "== Installeur : $BIN"
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libtinfo5 libncurses5 locales \
      libx11-6 libxrender1 libxtst6 libxi6 libfreetype6 fontconfig >/dev/null
  sudo locale-gen en_US.UTF-8 >/dev/null
  cp "$BIN" ~/xilinx_installer.bin && chmod +x ~/xilinx_installer.bin
  rm -rf "$X" && ~/xilinx_installer.bin --noexec --target "$X" >/dev/null
  # Modele de configuration : produit 2 = Vivado
  rm -f ~/.Xilinx/install_config.txt
  printf '2\n' | "$X/xsetup" -b ConfigGen >/dev/null
  cp ~/.Xilinx/install_config.txt "$CFG"
  # Seulement les puces Zynq-7000 (PYNQ-Z2 = xc7z020) : tout le reste a 0
  sed -i -E '/^Modules=/{s/:1(,|$)/:0\1/g; s/(Zynq-7000[^:,]*):0/\1:1/}' "$CFG"
  sed -i -E 's|^Destination=.*|Destination=/tools/Xilinx|; s/^(CreateProgramGroupShortcuts|CreateDesktopShortcuts|CreateFileAssociation)=1/\1=0/' "$CFG"
  echo "== Configuration :"; grep -E '^(Edition|Product|Destination)=' "$CFG"
  grep -o -E '[^=,]+:1' "$CFG"
  ;;
login)
  "$X/xsetup" -b AuthTokenGen
  ;;
install)
  sudo mkdir -p /tools/Xilinx && sudo chown "$USER" /tools/Xilinx
  "$X/xsetup" -a XilinxEULA,3rdPartyEULA -b Install -c "$CFG"
  S=$(ls /tools/Xilinx/*/Vivado/settings64.sh /tools/Xilinx/Vivado/*/settings64.sh 2>/dev/null | head -1)
  echo "settings64.sh : $S"
  source "$S" && vivado -version
  ;;
*)
  echo "Usage : $0 prepare | login | install"; exit 1 ;;
esac
