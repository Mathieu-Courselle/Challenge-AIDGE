# aidge_locod_optim — codeur Ballé optimisé (Aidge → Acetone → LoCod), CPU + FPGA

Chaîne complète :
1. **Aidge** : `export_aidge/bmshj2018-factorized/optim_export_acetone.py` optimise `ga.onnx` (53 canaux latents
   au lieu de 192, gamma creux, GDN fusionné) et l'exporte avec **Acetone** dans `export_ga_acetone_optim/`
   (C flottant, noyaux NEON, identique bit à bit à Aidge). Voir le README de cet export.
2. **LoCod** (ce dossier) : `gen_ga_locod.py` relit les poids **dans l'export Acetone**, quantifie conv2/4/6 en int8
   et produit `ga_locod.c`, fichier unique pour `locod.sh`.

## Répartition CPU / FPGA

| Étape | Où | Calcul |
|---|---|---|
| conv0 (3→128) + GDN ×3 | CPU, 2 cœurs | flottant, noyaux `noyaux_ga.h` de l'export Acetone (NEON) |
| quantification des activations | CPU | int8, une échelle **par canal** (compensée dans les poids) |
| conv2, conv4, conv6 (5×5, pas 2) | **FPGA (4 accélérateurs) + CPU (NEON int8)** | int8 × int8 → int32, tuiles de 16 canaux × 4×4 pixels |

Pourquoi :
- La GDN (racine carrée, division) et conv0 (3 canaux d'entrée seulement) restent sur le CPU.
- Les convolutions int8 sont **réparties dynamiquement** : l'accélérateur k traite les groupes de canaux
  k, k+4… depuis le début de sa liste (ses poids restent en BRAM), et 2 fils CPU prennent des tuiles **par la fin**
  de la liste la plus longue. Le calcul est entier : le résultat est **identique bit à bit** quel que soit
  l'exécutant, et la répartition s'équilibre seule selon la vitesse réelle du FPGA et du CPU.
  Estimation : un cœur A9 en NEON int8 (≈ 3 multiplications/cycle à 650 MHz) irait à peu près aussi vite que les
  4 accélérateurs réunis (≈ 13 multiplications/cycle à 100 MHz, hors accès DDR) : les utiliser ensemble est le plus rapide.
- **Échanges PS/PL réduits** : sur la carte, la tuile d'entrée est écrite directement dans la mémoire partagée de
  l'accélérateur, et les poids seulement quand le groupe change. `cp_param_and_result_to_accel_memory` recopiait
  toute la structure (66 ko, poids compris) à chaque tuile.
- L'accélérateur est **celui du portage `balle`** (déjà passé par Bambu et Vivado, timing respecté à 100 MHz).
- conv6 n'a que 53 canaux utiles (complétés à 64 pour les tuiles) : 4 groupes au lieu de 12.

## Qualité de compression (1 248 images de `DataSet/test`, `quantif_resultats.json`)

| | bpp | PSNR | symboles différents de l'original |
|---|---|---|---|
| g_a d'origine (CompressAI) | 0,3103 | 30,450 dB | — |
| optimisé Aidge, flottant (mode A) | 0,3103 | 30,450 dB | **0** / 3 833 856 |
| optimisé Aidge, int8 par canal (modes B, C, D) | 0,3110 | 30,432 dB | 26 750 (0,7 %) |
| *pour comparaison : int8 par couche (portage balle)* | *0,3135* | *30,408 dB* | *42 742* |

## Fichiers
| Fichier | Rôle |
|---|---|
| `ga_locod_core.c` | le programme (à modifier) : accélérateur, tuiles CPU NEON int8, répartition, `main` |
| `lecture_image.c` | lecture PNG / PPM / .bin (reprise de `aidge_locod`) |
| `gen_ga_locod.py` | export Acetone + `ga_locod_core.c` + `lecture_image.c` → `ga_locod.c` (25 Mo) |
| `canaux_latents.json` | correspondance des 53 canaux de sortie avec les 192 canaux de y |

## Utilisation (dans Ubuntu)
```bash
cd /mnt/d/aidge_project/locod_sandbox/aidge_locod_optim
. ~/aidge_project/venv_compressai/bin/activate
python3 gen_ga_locod.py                      # -> ga_locod.c (quelques minutes : calibration + évaluation)
gcc -DSANS_LOCOD -O2 -pthread ga_locod.c -lm -o pc && ./pc      # essai sur PC, sans LoCod
```
Fichiers pour la carte :
```bash
rsync -a /mnt/d/aidge_project/locod_sandbox/aidge_locod_optim/ ~/aidge_project/locod_sandbox/aidge_locod_optim/
cd ~/aidge_project/locod_sandbox
BAMBU_OPTIM="-O3 --clock-period=7" ./run_board.sh pynqz2 aidge_locod_optim/ga_locod.c 2>&1 | tee ~/build_ga_optim.log
```
Sur la carte (en root), avec `fpga.bin` et `locod-cpu` :
```bash
fpgautil -b fpga.bin
chmod +x locod-cpu
./locod-cpu                      # image de test intégrée, vérifiée contre Python
./locod-cpu image.png latents.bin
```
Le programme affiche le temps de 4 façons de calculer, et vérifie qu'elles concordent :
```
A. flottant, tout CPU (= Aidge)    :   ... ms
B. int8, convolutions CPU seul     :   ... ms  (conv0+GDN ... | conv2/4/6 ..., tuiles CPU 164 / FPGA   0)
C. int8, convolutions FPGA seul    :   ... ms
D. int8, convolutions FPGA + CPU   :   ... ms  (... tuiles CPU xx / FPGA yy)
int8 : B, C et D identiques bit a bit : OUI
```
`latents.bin` = sortie du mode D, 53×4×4 float32 (canaux actifs, voir `canaux_latents.json`).
Le nombre de fils CPU pour les tuiles se change à la compilation (`-DNB_TRAVAILLEURS=1`), mais `locod.sh` ne
transmet pas d'options : modifier la valeur par défaut dans `ga_locod_core.c` si besoin.

## Vérifié (06/11/2026)
- PC (`-DSANS_LOCOD`), simulation LoCod (`sim/locod_sim.c`), ARM Cortex-A9 (SDK PetaLinux, `-O2` comme
  `locod.sh`, sous QEMU) : **B, C et D identiques bit à bit** ; D = référence Python int8 (écart 0) ;
  A = référence Python flottante (0 symbole différent).
- Compilation pour la carte comme `locod.sh` (`-DTARGET_pynqz2`, liens avec `locod.c`, sans `-pthread`) : OK.
- **Non vérifié** : le fonctionnement sur la vraie carte (temps, écriture directe dans la mémoire partagée).

## Fichiers pour la carte (06/11/2026)
`locod_sandbox/build/aidge_locod_optim/` : `fpga.bin` (synchro 66 55 99 AA) et `locod-cpu`, plus les rapports Vivado.
- Bambu `-O3 --clock-period=7`, Vivado : **timing respecté à 100 MHz (WNS +0,037 ns)** ;
  ressources : 60,2 % LUT, 19,5 % registres, 57 % BRAM (comme le portage balle : même accélérateur).
- `locod-cpu` recompilé ensuite avec la quantification par canal (mêmes options que `locod.sh` :
  `-O2 -DTARGET_pynqz2`, liens avec `locod.c`). Le circuit FPGA ne dépend pas de la quantification.
- Temps attendus (estimation, à mesurer) : A 100–170 ms, B 70–100 ms, C 140–230 ms, D 55–80 ms par image 64×64.
