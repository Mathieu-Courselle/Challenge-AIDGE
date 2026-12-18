# aidge_locod — export Aidge du codeur Ballé, séparé CPU / FPGA pour LoCod

Point de départ : `export_aidge/bmshj2018-factorized/export_ga_test` (export C d'Aidge du codeur `g_a`,
bmshj2018-factorized qualité 3). **Aucune optimisation** : mêmes calculs flottants, mêmes boucles, même ordre
que `dnn/src/forward.c` ; seule la répartition CPU / FPGA change.

| Couche de `forward.c` | Où | Accélérateur |
|---|---|---|
| `data_0_Conv` (3→128, 64×64→32×32) | FPGA | 0 (`conv0`) |
| `data_1_Mul`, `data_1_Conv` (1×1), `data_1_Sqrt`, `data_1_Div` = GDN | CPU | |
| `data_2_Conv` (128→128, →16×16) | FPGA | 1 (`conv2`) |
| GDN 3 | CPU | |
| `data_4_Conv` (128→128, →8×8) | FPGA | 2 (`conv4`) |
| GDN 5 | CPU | |
| `data_6_Conv` (128→192, →4×4) = latents y | FPGA | 3 (`conv6`) |

La GDN reste sur le CPU : elle utilise `sqrt` et la division, que Bambu ne sait pas (bien) traduire en circuit.
Le CPU ne recalcule pas les convolutions : les résultats viennent uniquement du FPGA.

## Fichiers
| Fichier | Rôle |
|---|---|
| `aidge_core.c` | le code (à modifier) : 4 fonctions FPGA au format LoCod + GDN, lecture d'image, `main` |
| `gen_aidge_locod.py` | **concatène** `aidge_core.c` + les 14 fichiers de poids de l'export → `aidge_locod.c` (78 Mo, fichier unique pour `locod.sh`) |
| `image_vers_ppm.py` | image quelconque → PPM 64×64 (recadrage + redimensionnement si besoin) ; `.npy` Aidge → `.bin` |

## Utilisation (dans Ubuntu)
```bash
bash /mnt/d/aidge_project/locod_sandbox/install_locod_wsl.sh      # synchroniser la clé
cd ~/aidge_project/locod_sandbox/aidge_locod
python3 gen_aidge_locod.py                                        # -> aidge_locod.c
cd ..
./run_sim.sh aidge_locod/aidge_locod.c                            # compile la simulation PC (affiche l'usage)
./build/aidge_locod-sim mon_image.png latents.bin                 # essai sur PC
./run_board.sh pynqz2 aidge_locod/aidge_locod.c 2>&1 | tee ~/build_aidge.log   # fichiers pour la carte
```
Sur la carte (en root), avec `fpga.bin`, `locod-cpu` et l'image :
```bash
fpgautil -b fpga.bin
chmod +x locod-cpu
./locod-cpu image.png latents.bin
```
Entrée : **PNG 64×64** (8 bits, non entrelacé : RGB, RGBA, gris ou palette ; l'alpha est ignoré), lu par un
décodeur PNG intégré (aucune bibliothèque) ; ou PPM binaire (P6) 64×64 ; valeurs divisées par 255.
Ou `.bin` de 3×64×64 float32 (ordre C,H,W). Les images du dataset (PNG 64×64) s'utilisent directement.

Image d'une autre taille ou d'un autre format : la convertir d'abord (recadrage au centre + redimensionnement) :
```bash
. ~/aidge_project/venv_compressai/bin/activate
python3 aidge_locod/image_vers_ppm.py photo.jpg photo_64.png
```
Test du décodeur PNG : `python3 aidge_locod/test_png.py ./build/aidge_locod-sim` (après `run_sim.sh`).
Sortie : `latents.bin` = y, 192×4×4 float32 (même ordre que la sortie d'Aidge).

## Vérifié (05/11/2026)
- Entrée `input.npy` de l'export → sortie identique au programme d'Aidge (`stdout.txt`, écart 5·10⁻¹¹ = arrondi
  des 10 décimales affichées) ; écart avec `reference.npy` (PyTorch) 1,3·10⁻⁵.
- Image du dataset (`ARC-2010-ACD10-0054-011_003.png`) : écart avec PyTorch 1,6·10⁻⁵.
- Simulation LoCod : écart FPGA / CPU = 0 pour les 4 convolutions. Bambu accepte les 4 fonctions (0 erreur).
- Décodeur PNG (`test_png.py`) : sortie identique à l'octet près à celle obtenue via PPM pour 40 images du dataset,
  PNG sans compression / niveau 1 / niveau 9 / optimisé, RGBA, gris, gris+alpha, palette, bruit ; refus propre
  d'une image 100×80, d'un PNG 16 bits et d'un faux fichier.
- **Non vérifié** : le comportement réel sur la carte (convolutions flottantes en circuit, temps, mémoire).

## Fichiers pour la carte (05/11/2026)
`locod_sandbox/build/aidge_locod/` : uniquement `fpga.bin` (synchro 66 55 99 AA) et `locod-cpu`.
Repère : avec l'entrée de l'export Aidge (`input.npy` converti par `image_vers_ppm.py`), la sortie commence par
-0.579059 0.459878 -1.115766 2.025454.
Génération avec les options par défaut de LoCod (Bambu -O0). Timing respecté à 100 MHz (WNS +0,004 ns, marge très
faible) ; ressources : 19 % LUT, 12 % registres, 0 BRAM (les données restent en DDR).
