# locod_sandbox - prise en main de LoCod

Installation pas a pas sous Windows/WSL2 : voir **INSTALLATION_WSL.md**.

| Fichier | Role |
|---|---|
| `example/premier_exemple.c` | Exemple simple : 2 accelerateurs en parallele (addition de vecteurs, produit scalaire), verifies contre le CPU. |
| `example/main.c` | Exemple "mini-Balle" : conv 3x3 stride 2 + quantification sur FPGA, debit sur CPU. |
| `sim/locod.h`, `sim/locod_sim.c` | Simulation PC de l'API LoCod (DDR partagee, registres, polling) : teste la logique sans FPGA. |
| `install_locod_wsl.sh` | Dans Ubuntu : copie le bac a sable vers `~/aidge_project` et clone LoCod + sous-modules. A relancer apres chaque modification sur la cle. |
| `run_sim.sh [f.c]` | Compile + lance la simulation (gcc sous Linux, zig sous Windows). |
| `build_bambu.sh` | Construit l'image Docker `locod-panda` (Bambu HLS). |
| `setup_wsl.sh` | Ancienne version de l'installation Docker + Bambu (remplacee par INSTALLATION_WSL.md). |
| `hls_only.sh [f.c]` | Etape HLS seule : C -> Verilog pour chaque fonction `FPGA()` (sans Vivado). |
| `setup_pynqz2.sh` | Ajoute la cible PYNQ-Z2 a LoCod (design Vivado + Docker `sdk_pynqz2` + `locod_env.sh`). |
| `install_vivado.sh` | Installe Vivado 2022.2 (Zynq-7000) : `prepare`, `login` (toi), `install`. |
| `pynqz2_port/` | Design Vivado et Docker SDK PYNQ-Z2 ecrits pour ce projet (non publies par LoCod). |
| `run_board.sh cible [f.c]` | Chaine complete `locod.sh` (Docker + Vivado 2022.2 + SDK carte). |

Niveaux de test : 1) `./run_sim.sh` -> 2) `./hls_only.sh` (Docker + Bambu) -> 3) `./run_board.sh pynqz2` (Vivado + carte).
