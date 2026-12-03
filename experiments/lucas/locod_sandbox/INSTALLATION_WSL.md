# LoCod sous Windows 11 avec WSL2 : ce qui a été fait, commande par commande

Date : 15/10/2026. PC : Windows 11 Home, 24 cœurs, 32 Go RAM.
Le projet est sur `D:` = **clé USB FAT32**.

## Pourquoi Linux ?
LoCod (`locod.sh`) est un script bash qui pilote Docker (Bambu, SDK des cartes) et Vivado.
Rien de tout ça ne tourne nativement sous Windows. WSL2 fournit un vrai noyau Linux
(une petite machine virtuelle intégrée à Windows) : pas besoin de réinstaller le PC.

## Étape 1 : installer WSL2 + Ubuntu 22.04 (PowerShell, côté Windows)
```powershell
Start-Process wsl.exe -ArgumentList "--install","-d","Ubuntu-22.04","--no-launch" -Verb RunAs
```
- `wsl --install` active les composants Windows nécessaires et télécharge Ubuntu.
- `-d Ubuntu-22.04` : version supportée par Vivado 2022.x.
- `--no-launch` : n'ouvre pas l'assistant de création de compte (on le crée nous-mêmes à l'étape 2).
- `-Verb RunAs` : il faut les droits administrateur → fenêtre UAC « Oui ».

Vérification : `wsl -l -v` → `Ubuntu-22.04  Stopped  2` (le 2 = WSL2).

## Étape 2 : utilisateur Linux, systemd, montage de la clé USB (en root)
```powershell
wsl -d Ubuntu-22.04 -u root
```
puis dans Ubuntu :
```bash
useradd -m -s /bin/bash -G sudo lucas                         # crée l'utilisateur lucas
echo 'lucas ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/lucas     # sudo sans mot de passe
printf '[boot]\nsystemd=true\n[user]\ndefault=lucas\n' > /etc/wsl.conf   # systemd (pour Docker) + utilisateur par défaut
echo 'D: /mnt/d drvfs metadata,uid=1000,gid=1000,nofail 0 0' >> /etc/fstab  # monte la clé USB à chaque démarrage
```
- WSL monte `C:` automatiquement dans `/mnt/c`, mais **pas les disques amovibles** comme `D:`.
  La ligne `fstab` la monte dans `/mnt/d` (`nofail` : pas d'erreur si la clé est absente).
- `wsl --terminate Ubuntu-22.04` redémarre la distribution pour appliquer `wsl.conf`.
- ⚠ Pas de mot de passe sur le compte : pratique pour un poste perso. Pour en mettre un : `sudo passwd lucas`.

## Étape 3 : outils de base et Docker
```bash
sudo apt-get update
sudo apt-get install -y git make gcc docker.io libncurses5 locales rsync
sudo locale-gen en_US.UTF-8          # évite une erreur de locale de Vivado
sudo usermod -aG docker lucas        # docker sans sudo (effectif au prochain terminal)
sudo systemctl enable --now docker   # démarre Docker (et à chaque démarrage)
sudo docker run --rm hello-world     # test
```

## Étape 4 : copie de travail sur le disque Linux + re-clone de LoCod
```bash
bash /mnt/d/aidge_project/locod_sandbox/install_locod_wsl.sh
```
Ce script :
1. copie `locod_sandbox/` et `docs/` de la clé vers `~/aidge_project/` ;
2. convertit les fins de ligne Windows (`\r\n`) des `.sh` et les rend exécutables ;
3. re-clone LoCod (`git clone --depth 1`) et les sous-modules utiles
   (`locod-fpga`, `LoCod-docker-PandA`, `LoCod-docker-sdk-ultra96`), clonés à la main
   car les commits référencés par LoCod n'existent plus sur GitHub.

Pourquoi ne pas travailler directement sur la clé ? FAT32 ne gère ni les droits
d'exécution, ni les liens symboliques, ni la casse ; et `/mnt/d` est lent depuis Linux.
**On modifie les fichiers sur la clé (`D:\aidge_project\locod_sandbox`), puis on relance
ce script pour resynchroniser.** Il est sans risque à relancer.

## Étape 5 : simulation (aucun FPGA, aucun Docker)
```bash
cd ~/aidge_project/locod_sandbox
./run_sim.sh example/premier_exemple.c   # nouvel exemple simple
./run_sim.sh                             # exemple « mini-Ballé » (example/main.c)
```
`run_sim.sh` fait : `gcc -std=gnu11 -O2 -Wall -I sim <fichier.c> sim/locod_sim.c -lm`.
`-I sim` fait passer le `locod.h` de simulation avant le vrai : ton `.c` n'est pas modifié.

Résultat attendu de `premier_exemple.c` :
```
[sim] acc 0 (vec_add) : param @DDR+0x000000 (512 o), result @DDR+0x000200 (256 o)
[sim] acc 1 (dot_product) : param @DDR+0x001000 (512 o), result @DDR+0x001200 (4 o)
vec_add     : ... ns, c[0..4] = 1 4 7 10 13
dot_product : ... ns, s = 172704
Verification FPGA == CPU : OK
```

## Étape 6 : image Docker Bambu (HLS : C → Verilog)
```bash
./build_bambu.sh > ~/bambu_build.log 2>&1     # long : compile Bambu depuis les sources
docker run --rm locod-panda bambu --version
```
`build_bambu.sh` reprend le Dockerfile officiel (`LoCod-docker-PandA/panda`) en remplaçant
`make` par `make -j8` (8 compilations en parallèle au lieu d'une seule).

## Étape 7 : HLS seule (premier vrai test de LoCod, sans Vivado)
```bash
./hls_only.sh example/premier_exemple.c   # → build/hls/vec_add.v, build/hls/dot_product.v
```
Résultat obtenu le 15/10/2026 (image `locod-panda` : 8,5 Go) :

| Fonction | Fichier Verilog | Bascules (flip-flops) |
|---|---|---|
| `vec_add` | `build/hls/vec_add.v` | 352 |
| `dot_product` | `build/hls/dot_product.v` | 352 |
| `conv3x3_s2` (main.c) | `build/hls/conv3x3_s2.v` | 953 |
| `quantize` (main.c) | `build/hls/quantize.v` | 509 |

Une copie est sur la clé dans le dossier `locod_sandbox/build/hls/`.

**Piège rencontré :** `locod.sh` (et `hls_only.sh`) trouvent les accélérateurs avec
une simple recherche de texte (`grep`) : « tout ce qui suit `FPGA(` jusqu'à la
virgule ». Une ligne `printf("...", get_time_ns_FPGA(0), ...)` est donc prise pour un
appel à une fonction nommée `0)` et la compilation casse. Règle : ne jamais écrire
`FPGA(` ailleurs que dans les vrais appels (commentaires compris) ; ranger
`get_time_ns_FPGA(n)` dans une variable avant de l'afficher.

## Étapes restantes (manuelles : compte AMD, carte)
- **Vivado 2022.2** : télécharger l'installeur Linux sur amd.com (compte gratuit + formulaire
  d'export), le poser dans `D:\` ou `C:\Users\lucas\Downloads`, puis l'installer dans WSL
  dans `/tools/Xilinx/` (~100 Go, sur `C:` via le disque virtuel WSL).
- **SDK de la carte** (ex. `sdk-ultra96.sh`, généré par PetaLinux) puis
  `cd ~/aidge_project/LoCod && ./install.sh --enable-ultra96`.
- **Chaîne complète** : `./run_board.sh ultra96 example/premier_exemple.c`, puis sur la carte
  (en root) : `fpgautil -b fpga.bin && ./locod-cpu`.

## Ouvrir Ubuntu au quotidien
Menu Démarrer → « Ubuntu 22.04 », ou dans PowerShell : `wsl`.
Dans l'Explorateur Windows, les fichiers Linux sont visibles dans `\wsl$\Ubuntu-22.04\home\lucas\aidge_project`.

---

# Cible PYNQ-Z2 (Zynq-7020)

## Ce qui manquait dans LoCod
LoCod annonce la PYNQ-Z2 (`./locod.sh -t pynqz2`, `pynqz2_defs.h`), mais deux pièces ne sont
**pas publiques** sur GitHub (dépôts privés ou commits non poussés) :
1. le design Vivado PYNQ-Z2 dans `locod-fpga` (seuls Ultra96 et Enclustra sont publiés) ;
2. le Docker du SDK PetaLinux PYNQ-Z2 (`LoCod-docker-sdk-pynq-z2` → erreur 404).

Je les ai réécrites dans `locod_sandbox/pynqz2_port/` :

| Fichier | Rôle |
|---|---|
| `xilinx/pynqz2/configure_project_pynqz2.tcl` | Projet Vivado : puce `xc7z020clg400-1`, top `top_pynqz2` |
| `xilinx/pynqz2/scripts/create_bd_soc_wrapper_pynqz2.tcl` | Schéma : processeur PS7 ; `M_AXI_GP0` → registres LoCod à `0x43C00000` ; accélérateurs → `S_AXI_HP0` → DDR ; horloge 100 MHz |
| `xilinx/pynqz2/src/top_pynqz2.vhd` | Top VHDL, dérivé de `top_ultra96.vhd` (bus 32/64 bits au lieu de 128, broches DDR/MIO du PS7) |
| `docker-sdk/Dockerfile` | Image `sdk_pynqz2` : compilateur croisé `arm-linux-gnueabihf-gcc` (Cortex-A9, NEON), exécutable **statique** |

Les adresses viennent de `LoCod/locod-core/src/pynqz2_defs.h` (registres `0x43C00000`,
mémoire partagée `0x10000000`, 100 MHz) : le code C de LoCod n'est pas modifié.

## Installation du portage
```bash
cd ~/aidge_project/locod_sandbox
./setup_pynqz2.sh
```
1. copie `pynqz2_port/xilinx/pynqz2` dans `LoCod/submodules/locod-fpga/xilinx/` ;
2. ajoute le cas `pynqz2` dans `generate_vivado_project.tcl` et `-bin_file` à
   `write_bitstream` (sinon `locod.sh` ne trouve pas `fpga.bin`) ;
3. construit l'image Docker `sdk_pynqz2` ;
4. écrit `LoCod/locod_env.sh` (ce que fait `install.sh`, sans ses questions interactives).

## Compiler la partie CPU seule (testé ✅)
```bash
cd ~/aidge_project/LoCod
bash ./locod.sh --no-hard -t pynqz2 -f ../locod_sandbox/example/premier_exemple.c
file locod-output/locod-cpu   # ELF 32-bit LSB executable, ARM, EABI5, statically linked
```
⚠ Toujours lancer `locod.sh` avec **`bash`** : sa ligne `#!/bin/bash` est après la licence,
donc `./locod.sh` peut être exécuté par `sh` (« Bad substitution »).
⚠ `locod.sh` refuse de démarrer sans Vivado, même avec `--no-hard`.

## Installer Vivado 2022.2
1. (toi) Télécharger sur le site AMD (archives 2022.2) :
   « AMD Unified Installer for FPGAs & Adaptive SoCs 2022.2: **Linux** Self Extracting Web Installer »
   → `Xilinx_Unified_2022.2_1014_8888_Lin64.bin`, laissé dans `Téléchargements`.
2. `./install_vivado.sh prepare` : extrait l'installeur et génère une configuration
   « Vivado ML Standard » (gratuite) limitée aux puces **Zynq-7000**.
3. (toi) `./install_vivado.sh login` : tape ton e-mail et ton mot de passe AMD (jeton de téléchargement).
4. `./install_vivado.sh install` : télécharge et installe dans `/tools/Xilinx` (accepte les licences AMD).

## Chaîne complète
```bash
cd ~/aidge_project/locod_sandbox
./run_board.sh pynqz2 example/premier_exemple.c
# → LoCod/locod-output/ : fpga.bit, fpga.bin, locod-cpu
```
Sur la carte (en root) : `fpgautil -b fpga.bin` puis `./locod-cpu`.

⚠ Le design PYNQ-Z2 n'a pas encore été vérifié dans Vivado ni sur la carte.
⚠ LoCod écrit dans la DDR à partir de `0x10000000` via `/dev/mem` : la carte doit tourner
avec une image Linux qui **réserve** cette zone (image PetaLinux LoCod). Avec l'image PYNQ
officielle, cette mémoire appartient au noyau : risque de plantage de la carte.

## SDK officiel PYNQ-Z2 (cloud Viveris) — utilisé en priorité
Le SDK PetaLinux **2024.1** de la carte est sur le cloud Viveris
(`https://public.viveris-ext-tlse.fr/`, identifiants du challenge) : `sdk-pynqz2.sh` (≈ 250 Mo).
Il est placé dans `Téléchargements`. `setup_pynqz2.sh` le détecte et construit l'image
`sdk_pynqz2` avec `pynqz2_port/docker-sdk-official/Dockerfile`, qui suit le modèle Ultra96 de LoCod :
```bash
docker build -t sdk_pynqz2 <dossier contenant sdk-pynqz2.sh et le Dockerfile>
#   -> /sdk-pynqz2.sh -d /opt/petalinux-sdk -y   (installation silencieuse du SDK)
```
Compilateur obtenu : `arm-xilinx-linux-gnueabi-gcc` 12.2 (`-mthumb -mfpu=neon -mfloat-abi=hard -mcpu=cortex-a9`).
Testé ✅ : `locod-cpu` = ELF 32 bits ARM, **lié dynamiquement** aux bibliothèques du PetaLinux de la carte.
Sans ce fichier, `setup_pynqz2.sh` revient au compilateur de secours (`pynqz2_port/docker-sdk/`, exécutable statique).

## Vivado 2026.1 et sa licence (fait le 15/10/2026)
Installé avec `install_vivado.sh` (installeur `FPGAs_AdaptiveSoCs_Unified_SDI_2026.1_*_Lin64.bin`,
module « Zynq-7000 All Programmable SoC » seulement) : `/tools/Xilinx/2026.1/Vivado` (61 Go).

**La 2026.1 exige une licence même pour la xc7z020** (« Vivado Basic Tier License, Node Locked », gratuite,
sur le site AMD Product Licensing), liée à l'adresse MAC (« Host ID »).

Problème WSL : les adresses MAC de `eth0` et `docker0` **changent à chaque redémarrage de WSL**.
Solution : une interface virtuelle `xp0` à MAC fixe `02:00:00:a1:d6:e0`, recréée à chaque démarrage par
le service systemd `/etc/systemd/system/vivado-license-mac.service`. Le gestionnaire de licences d'AMD
(FlexLM) ne teste que les noms `xp0`, `eth0`, `bond0-9`, `vmnic0-9`, dans cet ordre (vu avec `strace`) :
`xp0` passe donc en premier.
```bash
/tools/Xilinx/2026.1/Vivado/bin/unwrapped/lnx64.o/lmutil lmhostid   # -> "020000a1d6e0"
```
`lmutil` a besoin de `/lib64/ld-lsb-x86-64.so.3` (lien vers `/lib64/ld-linux-x86-64.so.2`).

Host ID à donner à AMD : l'adresse MAC de la carte réseau de WSL (`ip link`, sans les « : »), type Ethernet MAC, Linux 64-bit, avec le nom de machine (`hostname`).
Le fichier `Xilinx.lic` obtenu se place dans `~/.Xilinx/` (Vivado l'y cherche par défaut).

## Premier bitstream PYNQ-Z2 ✅ (15/10/2026, Vivado 2026.1)
```bash
cd ~/aidge_project/locod_sandbox
./setup_pynqz2.sh                                   # apres chaque modification de pynqz2_port/
./run_board.sh pynqz2 example/premier_exemple.c     # ~5 min
```
Résultat : `fpga.bit`, `fpga.bin` (4 Mo) et `locod-cpu`, timing respecté à 100 MHz (WNS = +1,11 ns).
Copie sur la clé : `locod_sandbox/build/pynqz2_premier_exemple/`.

Corrections nécessaires pour y arriver :
- l'exemple ne doit pas contenir `init_locod(` dans un commentaire (lu par `locod.sh`) ;
- `top_pynqz2.vhd` : les ports `*_lock` du block design sont des vecteurs `(0 to 0)`, on branche donc `(0)` ;
  les ports `*_region` sont générés malgré `HAS_REGION 0` (sorties → `OPEN`, entrées → `"0000"`) ;
- ne pas lancer `run_board.sh` via `sg docker -c` : `sg` masque le code d'erreur.

Avertissements normaux : « overwriting previous definition of module … » (Bambu répète les mêmes
petits modules dans le `.v` de chaque accélérateur).

**Pas encore testé sur la carte.** Sur la PYNQ-Z2 (en root), avec les 3 fichiers copiés :
```bash
fpgautil -b fpga.bin
./locod-cpu
```
Attendu : `vec_add … c[0..4] = 1 4 7 10 13`, `dot_product … s = 172704`, `Verification FPGA == CPU : OK`.

## Validation du pipeline complet (23/10/2026) — `mon_code/exemple_pipeline.c`
Couche « matrice 16×16 × vecteur + biais » (accélérateur 0), puis « ReLU + quantification + max » (accélérateur 1).

| Étape | Commande | Résultat |
|---|---|---|
| Synchro | `bash /mnt/d/aidge_project/locod_sandbox/install_locod_wsl.sh` | OK |
| Simulation | `./run_sim.sh mon_code/exemple_pipeline.c` | `Verification FPGA == CPU : OK`, max = 1845 |
| HLS | `./hls_only.sh mon_code/exemple_pipeline.c` | matvec 544 FF / 3 DSP ; relu_quant 376 FF |
| Carte | `./run_board.sh pynqz2 mon_code/exemple_pipeline.c > ~/dernier_build.log 2>&1` | 0 erreur, WNS = +0,642 ns à 100 MHz |

Contrôles du résultat :
- `fpga.bit` : design `top_pynqz2`, puce `7z020clg400`, Vivado 2026.1 ;
- `fpga.bin` : contient le mot de synchronisation Xilinx `AA995566` (format chargé par `fpgautil`) ;
- `locod-cpu` : ELF 32 bits ARM, dynamique (`/lib/ld-linux-armhf.so.3`, PetaLinux 2024.1) ;
- `locod_top.vhd` : 2 accélérateurs instanciés ;
- carte des adresses du block design, cohérente avec `pynqz2_defs.h` :

| Bus | Adresse | Taille | Attendu par le programme |
|---|---|---|---|
| PS7 `M_AXI_GP0` → registres LoCod | `0x43C00000` | 64 Kio | `REG_AXI_ADDR 0x43C00000` ✅ |
| `S_AXI_HP0` → DDR | `0x00000000` | 512 Mio | `DMA_BASE_ADDR 0x10000000` (dans la plage) ✅ |
| Horloge FCLK0 | 100 MHz (réel 100,000) | | `FPGA_FREQ_HZ 100000000` ✅ |

Fichiers : `locod_sandbox/build/exemple_pipeline/` (`fpga.bit`, `fpga.bin`, `locod-cpu`, `build.log`).
**Non vérifiable sans la carte** : le comportement réel sur la PYNQ-Z2 (chargement, échanges DDR, résultats).
