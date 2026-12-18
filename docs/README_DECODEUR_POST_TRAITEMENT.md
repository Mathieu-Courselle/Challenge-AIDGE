# Décodeur et post-traitement (à lire avec les résultats)

Conformément à la réponse des organisateurs (le décodeur n'est pas imposé, le post-traitement est bienvenu s'il améliore les résultats), voici ce que notre chaîne utilise côté sol.

## Ce qui tourne sur la carte (compression)
- Encodeur g_a de bmshj2018-factorized qualité 8 (CompressAI), élagué de 192 à 128 canaux cachés, ré-entraîné et quantifié en int8 (QAT) ; 275 canaux de latents actifs sur 320.
- Calcul réparti entre le FPGA (fpga_8.bin) et les 2 cœurs ARM (locod-cpu), puis codage entropique rANS en C sur la carte (rans_enc.c, 1,4 ms par image).
- Le décodeur n'influence ni la durée ni le taux de compression : octets identiques quel que soit le décodeur.

## Ce qui tourne au sol (décodage)
- g_s (décodeur de synthèse) affiné sur DataSet/train à partir des latents int8 exacts produits par la carte.
- Post-traitement résiduel de 6 couches convolutives (PostTraitement, 48 canaux), 85 779 paramètres, appliqué à l'image reconstruite.
- Fichiers : sol/modele_q8n128.pth.tar, sol/decodeur_sol_q8n128.pth.tar, sol/modele_q8.py.

## Résultats (1 248 images du jeu de test, carte PYNQ-Z2, définitions officielles)
- Durée : 0,060 s par image. Taux de compression : 8,83 %.
- PSNR 38,31 dB, SSIM 0,9590, score officiel PSNR × SSIM : 36,86.
- Ce score est obtenu avec le décodeur au sol décrit ci-dessus (g_s affiné + post-traitement).
