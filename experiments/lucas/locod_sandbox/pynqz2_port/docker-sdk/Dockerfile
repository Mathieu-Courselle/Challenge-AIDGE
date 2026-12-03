# Image "sdk_pynqz2" : remplace le SDK PetaLinux PYNQ-Z2 de LoCod (depot non public).
# Compilateur croise ARM Cortex-A9 (armhf) d'Ubuntu ; executable lie en statique
# pour tourner sur n'importe quel Linux de la carte (PetaLinux ou image PYNQ).
FROM ubuntu:22.04

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install --yes --no-install-recommends \
        gcc-arm-linux-gnueabihf libc6-dev-armhf-cross make && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Meme nom de fichier que le SDK PetaLinux : locod.sh fait "source" de ce fichier
RUN mkdir -p /opt/petalinux-sdk && \
    printf '%s\n' \
      'export CC="arm-linux-gnueabihf-gcc -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard"' \
      'export LDFLAGS="-static"' \
      > /opt/petalinux-sdk/environment-setup-cortexa9t2hf-neon-xilinx-linux-gnueabi

RUN mkdir /workdir && chmod -R 777 /workdir
WORKDIR /workdir
