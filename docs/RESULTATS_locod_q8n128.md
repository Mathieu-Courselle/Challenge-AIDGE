# Résultats chaîne équipe q8n128 (locod-cpu 13 + fpga_8.bin)

Jeu de test : 1248 images 64x64. Décodage au sol : g_s affiné + post-traitement résiduel 6 couches.

| Mesure | Valeur | Seuil Légendaire |
|---|---|---|
| Durée (compression jusqu'aux octets, carte) | 0,060 s / image (16,7 img/s) | < 0,5 s |
| Taux de compression | 8,83 % (1085,6 octets, 2,12 bpp, 11,3:1) | < 30 % |
| PSNR | 38,31 dB (moyenne 3 canaux 38,44) | |
| SSIM gaussien | 0,9590 | |
| Score officiel PSNR x SSIM | 36,86 (variante 36,74) | > 35 |

- Score identique au modèle PyTorch flottant.
- Symboles différents carte/référence : 194,3 sur 5120 par image.
- Codeur rANS embarqué : 1,43 ms / image, écart de -2,48 octets par rapport à CompressAI.
- Décomposition (mesure sur 20 images) : conv0 + GDN CPU ~22 ms ; conv2/4/6 FPGA+CPU ~45 ms ; rANS 1,4 ms.
- locod-cpu 14 (20 images) : score, symboles et octets identiques ; mode D 65,1 ms contre 68,8 ms.
