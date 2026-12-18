# Image "sdk_pynqz2" avec le SDK PetaLinux 2024.1 OFFICIEL de la PYNQ-Z2
# (sdk-pynqz2.sh, recupere sur le cloud Viveris). Calquee sur LoCod-docker-sdk-ultra96.
# Contexte de build : un dossier contenant sdk-pynqz2.sh.
FROM ubuntu:22.04

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install --yes --no-install-recommends \
        python3 xz-utils file make && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY sdk-pynqz2.sh /
RUN chmod 755 /sdk-pynqz2.sh && \
    mkdir /opt/petalinux-sdk && \
    /sdk-pynqz2.sh -d /opt/petalinux-sdk -y && \
    rm -f /sdk-pynqz2.sh

RUN mkdir /workdir && chmod -R 777 /workdir
WORKDIR /workdir
