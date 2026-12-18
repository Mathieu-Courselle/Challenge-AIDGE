#!/usr/bin/env bash
# A lancer DANS Ubuntu (WSL2 ou Linux natif), depuis ce dossier.
# Installe ce qui est automatisable pour LoCod : Docker + image PandA/Bambu (HLS).
# Ce qui reste MANUEL (comptes/licences) : Vivado 2022.2, SDK PetaLinux de la carte.
set -e
LOCOD_DIR="$(cd "$(dirname "$0")/../LoCod" && pwd)"

echo "== 1. Paquets de base"
sudo apt update
sudo apt install -y git make gcc docker.io libncurses5 locales || sudo apt install -y git make gcc docker.io locales
sudo locale-gen en_US.UTF-8

echo "== 2. Docker utilisable sans sudo"
sudo usermod -aG docker "$USER"
sudo service docker start || true

echo "== 3. Image Docker PandA/Bambu (compilation de Bambu : 1 a 3 h)"
sudo docker build -t locod-panda "$LOCOD_DIR/submodules/docker/LoCod-docker-PandA/panda"

echo "== 4. Verification"
sudo docker run --rm locod-panda bambu --version | head -5
echo "OK. Fermez/rouvrez le terminal (groupe docker), puis lancez ./hls_only.sh"
