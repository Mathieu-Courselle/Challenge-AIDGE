# Codeur bmshj2018-factorized qualité 8 sur PYNQ-Z2 (CPU + FPGA)

Version q8, séparée du programme q3 (`../aidge_locod_optim`, inchangé). Même chaîne :
modèle (CompressAI, affiné sur le dataset) → ONNX → Aidge (optimisation) → Acetone (C) → programme LoCod.

## Chaîne complète
```bash
# Ubuntu, dans export_aidge/bmshj2018-factorized-q8 (venv_compressai)
python3 affiner_q8.py 8 8                              # affinage + QAT -> affine_q8.pth.tar (≈ 45 min)
python3 export_balle_q8.py --ckpt affine_q8.pth.tar    # -> ga_q8.onnx, gs_q8.onnx
python3 etude_canaux_actifs.py --ckpt affine_q8.pth.tar   # -> canaux_morts_compressai_q8.json
# Windows (PowerShell), même dossier
..\..\py_env_aidge\Scripts\python.exe optim_export_acetone_q8.py   # -> export_ga_acetone_optim_q8
# Ubuntu, dans locod_sandbox/aidge_locod_q8
python3 gen_ga_locod.py --ckpt affine_q8.pth.tar       # -> ga_locod.c, quantif_resultats.json, canaux_latents.json
gcc -DSANS_LOCOD -O2 -pthread ga_locod.c -lm -o pc && ./pc      # vérification sur PC
# circuit + programme carte (≈ 15 min) : depuis ~/aidge_project/locod_sandbox
BAMBU_OPTIM="-O3 --clock-period=7" ./run_board.sh pynqz2 aidge_locod_q8/ga_locod.c
```
Le circuit ne dépend pas des valeurs des poids (chargés au démarrage) : après un nouvel affinage, il suffit
de régénérer `ga_locod.c` et de recompiler `locod-cpu` avec le SDK (`-O2 -pipe -g -DTARGET_pynqz2`, avec `locod.c`).

## Répartition
| Étape | Exécutant |
|---|---|
| conv0 (3 → 192), entiers | CPU, 2 fils NEON |
| GDN + quantification int8 (×3) | CPU, 2 fils NEON |
| conv2 (192 → 192), int8 | **FPGA v3 (80 canaux, poids en BRAM)** + CPU (112 canaux, et vol de tâches FPGA en fin de couche) |
| conv4 (192 → 192), conv6 (192 → 275), int8 | CPU, 2 fils NEON |

Accélérateur v3 : 16 banques × 2 demi-mémoires de 3 000 mots, 256 MAC par itération, 189 849 cycles par tâche
de 80 canaux × 4×4 pixels (simulation Bambu + Verilator, `cycles_v3/`), plus ≈ 2,8 ms de lecture de l'entrée en DDR.

## Fichiers
- `ga_locod_core.c` (source), `gen_ga_locod.py` (générateur), `lecture_image.c`
- `etude_quantif.py` (sensibilité int8, centiles, correction de biais), `etude_metriques.py` (définitions de PxS)
- `cycles_v3/` : simulation au cycle près de l'accélérateur
- côté sol : `export_aidge/bmshj2018-factorized-q8/evaluer_latents_q8.py` (taux, PSNR, SSIM, PxS depuis `latents_flux.bin`)
