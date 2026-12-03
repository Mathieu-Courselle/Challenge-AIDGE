#!/usr/bin/env bash
# Installe l'espace de travail LoCod dans Ubuntu (WSL2) : ~/aidge_project
# Usage (dans Ubuntu) : bash /mnt/d/aidge_project/locod_sandbox/install_locod_wsl.sh
# Idempotent : on peut le relancer sans risque.
set -e
SRC="${AIDGE_PROJECT:-/mnt/d/aidge_project}"   # la cle USB (FAT32) vue depuis Linux
DST="$HOME/aidge_project"         # copie de travail sur le disque Linux (ext4)
export GIT_TERMINAL_PROMPT=0      # jamais de demande d'identifiants GitHub

# 0) Monter la cle USB si besoin (WSL ne monte pas les disques amovibles)
if ! mountpoint -q /mnt/d; then
  sudo mkdir -p /mnt/d
  sudo mount -t drvfs D: /mnt/d -o metadata,uid=$(id -u),gid=$(id -g)
fi

# 1) Copier le bac a sable et la doc (sans les binaires Windows)
mkdir -p "$DST"
rsync -a --exclude build/ "$SRC/locod_sandbox/" "$DST/locod_sandbox/"
rsync -a "$SRC/docs/" "$DST/docs/"
sed -i 's/\r$//' "$DST"/locod_sandbox/*.sh        # fins de ligne Windows -> Linux
chmod +x "$DST"/locod_sandbox/*.sh

# 2) Re-cloner LoCod proprement + sous-modules (cf. docs/guide_locod.html, §1.3)
cd "$DST"
[ -d LoCod/.git ] || git clone --depth 1 https://github.com/viveris/LoCod.git
cd LoCod
clone() {   # $1 = url, $2 = dossier ; ne reclone que si le dossier est vide
  if [ -z "$(ls -A "$2" 2>/dev/null)" ]; then rm -rf "$2"; git clone --depth 1 "$1" "$2"; fi
}
clone https://github.com/viveris/locod-fpga.git               submodules/locod-fpga
clone https://github.com/viveris/LoCod-docker-PandA.git       submodules/docker/LoCod-docker-PandA
clone https://github.com/viveris/LoCod-docker-sdk-ultra96.git submodules/docker/LoCod-docker-sdk-ultra96

echo "OK : espace de travail pret dans $DST"
ls "$DST" "$DST/LoCod/submodules/docker"
