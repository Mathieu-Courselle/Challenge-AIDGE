# Codeur g_a (bmshj2018-factorized, qualité 3) optimisé dans Aidge, exporté avec Acetone

Généré par `../optim_export_acetone.py` à partir de `../ga.onnx` (Aidge 0.10.1, aidge_export_acetone 0.4.0a0),
avec les noyaux de `../noyaux_acetone/` (`noyaux_ga.h`, `conv2d_rapide.jinja`, `gdn.jinja`).
Pour le régénérer (Windows, depuis `export_aidge/bmshj2018-factorized`) :

```
..\..\py_env_aidge\Scripts\python.exe optim_export_acetone.py
```
`--noyau-acetone` : gabarits d'origine d'Acetone, sans fusion du GDN (pour comparer) ; `--sortie DOSSIER`.
⚠ La régénération efface ce dossier, y compris `bin/` (binaire ARM à recompiler, voir plus bas).

Version pour LoCod (CPU + FPGA) : `locod_sandbox/aidge_locod_optim/`, construite à partir de cet export.

## Résultats

| | Origine (`ga.onnx`, Acetone de base) | Optimisé |
|---|---|---|
| Nœuds de calcul | 16 | **7** (4 PaddedConv2D + 3 GDN fusionnés) |
| Canaux latents calculés | 192 | **53** |
| Paramètres | 1 493 312 (5,97 Mo) | 1 048 373 (4,19 Mo), dont gamma creux : 30,7 % non nuls |
| Mémoire de travail (`mem[]`) | 3,44 Mo | **1,05 Mo** |
| Compression (1 248 images de test) | 0,3103 bpp, 30,450 dB | **identique : 0 symbole différent sur 3,8 M** |
| PC, gcc -O3, 1 fil | 97 ms | **15 ms** |
| PC, gcc -O3, 2 fils | — | **8,3 ms** |

PC = WSL, moyenne sur 30 inférences. **Temps sur la PYNQ-Z2 à mesurer** (sous QEMU les temps ne veulent rien dire).

## Optimisations

Dans Aidge (graphe et poids) :
1. **Élagage des 139 canaux latents morts** de conv6 (poids quasi nuls) : symbole toujours 0 sur les 1 248 images
   de test (`../etude_canaux_morts.py`). On ne les calcule ni ne les transmet.
2. **Gamma du GDN ≤ 1e-6 mis à zéro** (70 % des coefficients) : 1 symbole différent sur 3,8 millions dans l'étude
   PyTorch (`../etude_gamma.py`), 0 avec la chaîne complète. GDN : 22 M → 7 M multiplications.
3. **GDN fusionné** en un méta-opérateur Aidge (`Mul → Conv2D 1×1 → Sqrt → Div`) : un seul passage par blocs de
   32 pixels, plus de tampons intermédiaires (mémoire 1,57 → 1,05 Mo).
4. Nettoyage du graphe, Pad + Conv dans `PaddedConv2D`, mémoire optimisée, et **correction d'un bug** de la chaîne
   Aidge 0.10 → Acetone 0.4 (mémoire comptée 4 fois : 6,3 Mo réservés au lieu de 1,57 Mo).

Dans les noyaux C (`noyaux_ga.h`, utilisés à la place des gabarits d'Acetone) :
5. **NEON explicite** (intrinsics) sur le Cortex-A9, SSE2 sur PC : vectorisé même en `-O2` sans `-ffast-math`
   (c'est le cas dans `locod.sh`).
6. **2 fils (pthreads)** = les 2 cœurs du Zynq ; macro `NB_THREADS` (1 = sans pthread).
7. Convolution : un canal d'entrée à la fois recopié avec ses bords à zéro (plus aucun test de bord),
   **4 canaux × 8 pixels** par passage (8 accumulateurs : couvre la latence de VMLA sur Cortex-A9).
8. GDN : gamma **creux (CSR)**, 8 accumulateurs, racine et division exactes.
9. **Résultat identique bit à bit à Aidge** : chaque sortie reçoit ses termes dans le même ordre qu'Aidge, et les
   multiplications-additions NEON/SSE ne sont pas fusionnées (comme le calcul scalaire).

## Vérifications
- Aidge (backend cpu) : modèle optimisé / modèle d'origine : écart max 7,6e-6 sur les canaux actifs.
- C généré, compilé en -O2 et -O3, 1 et 2 fils, sur PC (SSE2) et sur ARM (SDK PetaLinux, NEON, sous QEMU) :
  **écart 0 avec Aidge**.
- Chaîne complète sur les 1 248 images de test (`locod_sandbox/aidge_locod_optim/gen_ga_locod.py`) :
  0,3103 bpp / 30,450 dB comme l'original, 0 symbole différent.
- **Non lancé sur la vraie carte.**

## Utilisation
Sur PC :
```
gcc -O3 -pthread -I dnn -I dnn/include main.c dnn/src/forward.c -lm -o bin/run_export
./bin/run_export                         # test contre data/sortie_ref.bin
./bin/run_export image.bin latents.bin   # 1x3x64x64 float32 NCHW dans [0,1] -> 53x4x4 float32
./bin/run_export --bench 20              # temps moyen
```
`-DNB_THREADS=1` pour un seul fil. (Le `Makefile` d'Acetone compile en `-O0 -g` : à éviter pour mesurer.)

Sur la PYNQ-Z2, depuis ce dossier (il faut `bin/` et `data/`) :
```
./bin/run_export_arm --bench 10
```
Recompiler pour l'ARM (dans WSL, depuis une copie de ce dossier sous `/tmp/arm`) :
```
docker run --rm -v /tmp/arm:/w -w /w sdk_pynqz2 bash -c '. /opt/petalinux-sdk/environment-setup-cortexa9t2hf-neon-xilinx-linux-gnueabi && $CC -O3 -pthread -I dnn -I dnn/include main.c dnn/src/forward.c -lm -o bin/run_export_arm'
```

API : `model_forward(const float *image, float **latents)` dans `dnn/include/forward.h`.

**Format de sortie** : 53 canaux × 4 × 4. Le canal k de la sortie est le canal `canaux_actifs[k]` de y
(`canaux_latents.json`, tableau `canaux_actifs` dans `main.c`). Au sol, pour revenir au format 192 × 4 × 4,
mettre la médiane du modèle d'entropie dans les 139 canaux morts (`medianes_canaux_morts` dans le JSON, ou
fonction `latents_vers_192()` de `main.c`).

## Limites
- Acetone 0.4 ne gère que le **float32** : l'INT8 est fait dans la version LoCod.
- Déplier `PaddedConv2D` en `Pad` + `Conv2D` : le gabarit `Pad` d'Acetone 0.4 est faux en 4D.
- `mem[]` est un `unsigned char` sans alignement explicite (gabarit Acetone) ; les noyaux utilisent des accès
  non alignés (`vld1q`, `_mm_loadu_ps`), donc sans risque.
