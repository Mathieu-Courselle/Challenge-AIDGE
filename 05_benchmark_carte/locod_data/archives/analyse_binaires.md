# Analyse des binaires `locod-cpu` (désassemblage, 6 novembre 2026)

Commande : `sh analyse_neon.sh "locod-cpu N"` (llvm-objdump + readelf, le binaire n'est pas exécuté).
Tous les binaires : ARM 32 bits, ARMv7-A, VFPv3, NEONv1, hard-float (`/lib/ld-linux-armhf.so.3`).

| Version | `vmlal.s16` | Autres instructions NEON de calcul | Symboles ou textes nouveaux |
|---|---|---|---|
| 3 | 8 | `vmla.f32` 24 | diagnostic absent |
| 4 | 200 (dans `travailleur_cpu`) | `vmla.f32` 25 | diagnostic par couche |
| 5 | 200 (dans `travailleur_cpu`) | `vmla.f32` 25 | mêmes que la 4 à quelques lignes près |
| 6 | 40 | `vmull.s8` 8, `vmlal.s8` 8, `vpadal.s16` 8, `vmla.f32` 25 | `conv0_int16`, `conv0_tache`, `noyau_parallele`, `GDN_VAL0/1/2`, `GDN_BETA`, `GDN_ROW/COL`, banc FPGA (conv2) |
| 7 | 40 | `vmull.s8` 200, `vmla.i32` 259, `vmlal.s8` 8, `vmla.f32` 35 | `fpga_deux`, `conv2_fpga_0/1`, `gdn_quant_rapide`, `gdn_quant_exact`, `choisir_gdn_quant`, `param_v2`, `par_liste`, « chargement des poids de conv2 dans le FPGA (une fois) », tâches de 64 canaux |

Lecture : le passage de la version 3 à la 4 introduit le noyau NEON int8 (313 → 137 ms). La version 6 réécrit ce noyau (instructions sur 8 bits) et passe conv0 en entiers (23 → 5 ms). Les noms de symboles indiquent l'intention ; seule la mesure sur la carte dit le gain. Ces comptes sont des comptes d'instructions statiques, pas des temps.
La version 7 (avec `fpga 4.bin`, 1 259 562 octets différents de `fpga 3.bin`) ne garde que conv2 sur le FPGA, avec 2 accélérateurs et les poids résidents.
Aucune option de ligne de commande dans les binaires 4 et 5 (pas de choix d'une seule configuration A à D), ce qui limite la mesure d'énergie.

## Version 8 (avec `fpga 4.bin`, mesurée le 6 novembre 2026)

Désassemblage identique à la version 7 pour les instructions de calcul (`vmull.s8` 200, `vmla.i32` 259, `vmlal.s16` 40, `vpadal.s16` 8, `vmlal.s8` 8) ; `vrsqrte.f32` 4 et `vsqrt.f32` 2. Le gain vient donc de la réorganisation du code, pas de nouvelles instructions. Nouveaux libellés : `GDN rapide ... copie + carres | sommes creuses + 1/sqrt + quantification | rangement HWC`, `choisir_gdn_quant`, `t_prep_fpga`, `t_attente_fpga`.

## Version 9 (avec `fpga 5.bin`, 6 novembre 2026)

Mêmes instructions NEON de calcul que les versions 7 et 8 (`vmull.s8` 200, `vmla.i32` 259). `fpga 5.bin` est identique octet pour octet à `fpga 4.bin`. Nouveauté : l'option `--flux img1.png img2.png ...` (images enchaînées, FPGA en continu), qui écrit `latents_flux.bin`, affiche « flux de N images : X ms au total, Y ms par image (tuiles conv2 CPU / FPGA) » et une configuration « E. int8, flux, FPGA en continu » vérifiée contre D. Lancement : `bash lancer_flux.sh N` (voir `lancer_flux.sh`).

## Version 10 (avec `fpga 5.bin`, 6 novembre 2026)

Mêmes instructions NEON de calcul. Nouveauté : variable d'environnement `PART_CPU` (valeur par défaut « dynamique » d'après les chaînes du binaire), affichée dans la ligne du flux (« tuiles conv2 CPU / FPGA, PART_CPU »). Utilisation : `PART_CPU=<valeur> ./locod-cpu 10 --flux img...` ; l'échelle de la valeur (fraction, pourcentage ou nombre de tuiles) se lit sur le nombre de tuiles CPU / FPGA affiché.
