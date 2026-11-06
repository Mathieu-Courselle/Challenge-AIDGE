# Analyse des binaires `locod-cpu` (désassemblage, 6 novembre 2026)

Commande : `sh analyse_neon.sh "locod-cpu N"` (llvm-objdump + readelf, le binaire n'est pas exécuté).
Tous les binaires : ARM 32 bits, ARMv7-A, VFPv3, NEONv1, hard-float (`/lib/ld-linux-armhf.so.3`).

| Version | `vmlal.s16` | Autres instructions NEON de calcul | Symboles ou textes nouveaux |
|---|---|---|---|
| 3 | 8 | `vmla.f32` 24 | diagnostic absent |
| 4 | 200 (dans `travailleur_cpu`) | `vmla.f32` 25 | diagnostic par couche |
| 5 | 200 (dans `travailleur_cpu`) | `vmla.f32` 25 | mêmes que la 4 à quelques lignes près |
| 6 | 40 | `vmull.s8` 8, `vmlal.s8` 8, `vpadal.s16` 8, `vmla.f32` 25 | `conv0_int16`, `conv0_tache`, `noyau_parallele`, `GDN_VAL0/1/2`, `GDN_BETA`, `GDN_ROW/COL`, banc FPGA (conv2) |

Lecture : le passage de la version 3 à la 4 introduit le noyau NEON int8 (313 → 137 ms). La version 6 réécrit ce noyau (instructions sur 8 bits) et passe conv0 en entiers (23 → 5 ms). Les noms de symboles indiquent l'intention ; seule la mesure sur la carte dit le gain. Ces comptes sont des comptes d'instructions statiques, pas des temps.
Aucune option de ligne de commande dans les binaires 4 et 5 (pas de choix d'une seule configuration A à D), ce qui limite la mesure d'énergie.
