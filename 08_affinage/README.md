# 08 – Affinage du modèle sur notre dataset

`affiner.py` affine `bmshj2018_factorized` (qualité 3, architecture inchangée) sur le dataset, avec 10 % des images réservées pour une mesure honnête.
Lancer : `python3 affiner.py /mnt/c/Users/hugop/Downloads/DataSet/DataSet 20` (venv-cai actif, GPU conseillé).
Sortie : `finetuned_q3.pth` (poids), `resultats_affinage.csv`, tableau origine/affiné sur entraînement et jeu réservé.
Attention : de nouveaux poids imposent de refaire l'export Aidge/Acetone et de régénérer `locod-cpu` et le bitstream (poids intégrés).

## Résultats (5 novembre 2026)

10 880 images (9 792 entraînement, 1 088 réservées), 20 époques, patch 64, lot 32, pas 1e-5, RTX 3060 : environ 22 s par époque.
Jeu réservé : 30,44 dB / 0,299 bpp -> 30,58 dB / 0,291 bpp (+0,14 dB, -2,7 % de débit). Entraînement : +0,15 dB, -2,8 % : pas de mémorisation.
Gain modeste ; le levier le plus important pour le FPGA est l'entraînement conscient de la quantification int8 (perte int8 : 1,4 dB). Détails : `docs/resultats.md`.
Les poids `finetuned_q3.pth` (environ 12 Mo) ne sont pas versionnés.
`codec.py` (encodage / décodage d'une image avec ces poids) : voir l'en-tête du fichier.
