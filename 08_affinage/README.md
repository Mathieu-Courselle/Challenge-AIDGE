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

## Entraînement conscient de l'int8 (QAT) – `affiner_qat.py`

Simule l'int8 (poids par canal, entrées par couche, comme sur la carte) pendant l'entraînement, pour réduire la perte de 1,4 dB de l'int8. Même découpage 90 / 10 par image que `affiner.py`.
Lancer : `python3 affiner_qat.py /mnt/c/Users/hugop/Downloads/DataSet/DataSet 10` (ou, en partant des poids affinés : `... 10 64 32 5e-6 finetuned_q3.pth`).
Sorties : `qat_q3.pth`, `qat_q3_int8.npz` (poids int8 + échelles pour l'export), `qat_echelles.json`, `resultats_qat.csv`, et un tableau flottant / int8 sans entraînement / int8 après QAT sur le jeu réservé.
Résultat (6 novembre 2026, jeu réservé de 1 088 images) : int8 sans entraînement 27,90 dB, int8 après QAT **29,42 dB** (flottant d'origine 30,44 dB), débit 0,293 -> 0,289 bpp (voir `docs/resultats.md`). Comme pour l'affinage, de nouveaux poids imposent de régénérer l'export, `locod-cpu` et le bitstream.
