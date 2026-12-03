# Chaîne de l'équipe (Aidge → Acetone → LoCoD : locod-cpu 12 + fpga 7.bin), qualité 8

Mesures sur la PYNQ-Z2, 200 images de test, définition officielle des organisateurs (produit des moyennes PSNR × SSIM gaussien).

| Métrique | Mesuré | Seuil Légendaire |
|---|---|---|
| Durée de l'encodeur (flux, FPGA + CPU) | 0,059 s par image (hors codage entropique) | < 0,5 s |
| Taux de compression | 9,37 % | < 30 % |
| Score PSNR × SSIM | 34,00 (niveau Or) ; PyTorch float : 35,84 | > 35 |

Diagnostic (`diagnostic.txt`) : le tri des canaux (275 sur 320) ne coûte rien ; la perte de 1,83 point vient de la quantification int8.
Pistes : quantification par canal d'entrée (comme dans `balle.c`) et codage entropique sur la carte pour la durée officielle.
