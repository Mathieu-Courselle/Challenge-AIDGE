# Archives des mesures du 6 novembre 2026 (locod-cpu 3 à 6)

| Fichier | Contenu |
|---|---|
| `locod3_sortie_filtree.txt` | `locod-cpu 3` : lignes C et D (390,4 et 256,0 ms) et vérifications, extraites de la sortie complète (52 Ko de journaux de l'accélérateur). Les lignes A et B de cette série ne figurent pas dans ce fichier |
| `locod4_diag_6images.txt` | `locod-cpu 4` : diagnostic de l'image 0 et moyennes des 6 images |
| `locod6_6images_sortie_complete.txt` | `locod-cpu 6` : sortie complète du lanceur (6 images, temps, PSNR, diagnostic) |
| `carte_etat_et_locod4_repetition.txt` | État de la carte (`top`, `free`, `ps`) et répétition de `locod-cpu 4` |
| `analyse_binaires.md`, `analyse_neon.sh` | Comptage des instructions NEON dans les binaires 3 à 6 |

Non archivé : `locod-cpu 5` n'a pas été exécuté sur la carte ; les 3 lancements de `locod-cpu 3` (moyennes A 536,7 / B 312,9 / C 389,3 / D 246,6 ms) ne sont conservés que sous forme de moyennes dans `docs/resultats.md` ; les latents (`lat*.bin`) ne sont pas versionnés.
Les résultats courants du lanceur restent dans `../` (`diag4.txt`, `resultats_locod4.txt`, `comparaison_locod4.txt`, `planche_locod4.png`), écrasés à chaque lancement : ils correspondent actuellement à `locod-cpu 6`.
