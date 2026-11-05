# 07 – Test du code C exporté par Acetone sur le CPU (PC puis carte)

Mesure le temps de l'**encodeur g_a** de `bmshj2018_factorized` exporté par Acetone (`export_ga/`, code C en flottant 32 bits, boucles simples) :
une image 3x64x64 en entrée, 192x4x4 = 3072 valeurs en sortie, comparées à `reference.npy` (sortie de PyTorch / Aidge).

| Fichier | Rôle |
|---|---|
| `bench_ga.c` | Programme de mesure : appelle `model_forward` de l'export N fois, affiche le temps de chaque exécution, compare la sortie à la référence |
| `test_pc.sh` | Compile et lance sur le CPU du PC |
| `test_carte.sh` | Compile pour la carte (Docker `sdk_pynqz2`), envoie, lance sur la carte |

Le dossier d'export (`export_ga/`, environ 100 Mo de poids écrits en C) n'est pas dans ce dépôt : il reste chez celui qui l'a généré. Les scripts le lisent sans le modifier.

## Utilisation

```bash
cd ~/Challenge-AIDGE/07_test_acetone_ga
bash test_pc.sh ~/export_ga 5            # 1. sur le CPU du PC (5 executions)
sudo service docker start
bash test_carte.sh ~/export_ga 3         # 2. sur le CPU de la carte (3 executions)
```

(Remplacer `~/export_ga` par l'endroit où le zip `export_ga.zip` a été décompressé.)

## À savoir

- Le `Makefile` fourni avec l'export compile en `-O0 -g -fopenmp` (pas d'optimisation) : à utiliser pour déboguer, pas pour mesurer. Ici : `-O2`.
- La vérification affiche l'écart maximal avec la référence (attendu : de l'ordre de 1e-5) et le nombre de latents arrondis différents (attendu : 0 sur 3072).
- Seul l'encodeur est mesuré : pas de codage entropique, pas de décodeur, et une seule image intégrée à l'export.

## Résultats (5 nov 2026)

| CPU | Temps g_a (float32, C Acetone, -O2) | Vérification |
|---|---|---|
| PC (Debian/WSL) | moyenne 166,1 ms (5 exécutions : 157 à 179 ms) | écart max 1,287e-05, 0/3072 latents différents |
| Carte PYNQ-Z2 (Cortex-A9) | moyenne 4346 ms (3 exécutions : 4335 / 4340 / 4365 ms) | écart max 1,287e-05, 0/3072 latents différents |

Lecture :
- Le code Acetone est **correct sur la carte** (même sortie que PyTorch/Aidge, bit à bit après arrondi).
- Débit sur la carte : environ 150,7 MMAC / 4,35 s, soit **≈ 35 MMAC/s**, contre ≈ 63 MMAC/s pour mon C naïf et ≈ 220 MMAC/s pour la version NEON.
- Comparaison avec l'encodeur « tout CPU » de `locod-cpu` (1209 ms) : l'export Acetone brut est **≈ 3,6 fois plus lent** ; face au `balle` NEON (911 ms) : ≈ 4,8 fois.
- Le CPU de la carte est ≈ 26 fois plus lent que le PC sur ce code.
- Conclusion : c'est la base (« avant optimisation ») de la chaîne ; l'intérêt de LoCoD est de passer de ≈ 4,3 s à ≈ 0,9 s (NEON + FPGA).
