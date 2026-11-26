# Bilan du modèle : initial puis final

Modèle : Ballé `bmshj2018_factorized` (CompressAI, qualité 3), encodeur porté sur PYNQ-Z2 (chaîne Aidge, Acetone, LoCoD).

## Le modèle, initial puis final

| | Initial (float32) | Final (int8 + FPGA) | Évolution |
|---|---|---|---|
| Mémoire | 11 666 kB | ≈ 3 210 kB | −72,5 % |
| Nombre de paramètres | 2 986 435 | 2 986 435 | inchangé |
| Durée de compression de l'encodeur | 297 ms (float, CPU) | 56 ms (flux) / 60 ms (image seule) | ×5,3 plus rapide |
| PSNR × SSIM | 23,25 | 23,22 | −0,03 : qualité préservée |

## Les métriques du concours, sur la carte

| Métrique | Résultat | Objectif Légendaire | Écart | Niveau atteint |
|---|---|---|---|---|
| Durée de compression | 0,056 s | < 0,5 s | −0,44 s (marge ×9) | Légendaire |
| Taux de compression | 1,47 % | < 30 % | −28,5 points (marge ×20) | Légendaire |
| PSNR × SSIM | 23,2 | > 35 | −11,8 (il manque 6,8 pour l'Or) | Argent |

## Remarques

- Le nombre de paramètres ne change pas : l'int8 réduit la taille de chaque poids (1 octet au lieu de 4), pas leur nombre. Seul un élagage des canaux inutilisés (53 actifs sur 192) le réduirait (≈ 2,10 M pour le modèle complet), à confirmer sur tout le dataset.
- Les mesures viennent d'un échantillon d'images du jeu `test` (64×64), pas du dataset complet (1 248 images dans `test`, 9 632 dans `train`).
- Les durées sont celles de l'encodeur seul (`locod-cpu 10`, `fpga 5.bin`).
