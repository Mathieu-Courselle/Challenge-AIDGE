#!/usr/bin/env bash
# Construit l'image Docker "locod-panda" (Bambu HLS v0.9.8) a partir du
# Dockerfile officiel LoCod, en compilant sur plusieurs coeurs (make -j8).
# Usage (dans Ubuntu) : ./build_bambu.sh      Journal : ~/bambu_build.log
set -e
DF=~/aidge_project/LoCod/submodules/docker/LoCod-docker-PandA/panda/Dockerfile
CTX=$(mktemp -d)
sed 's/^\( *\)make &&/\1make -j8 \&\&/' "$DF" > "$CTX/Dockerfile"
grep -n 'make -j8' "$CTX/Dockerfile"
docker build -t locod-panda "$CTX"
docker run --rm locod-panda bambu --version | head -5
