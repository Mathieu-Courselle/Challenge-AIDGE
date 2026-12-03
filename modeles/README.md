# modeles/ — EXPÉRIMENTATION (plan de secours, hors chaîne officielle)

Ce dossier contient un modèle expérimental : Ballé bmshj2018_factorized qualité 8 (N=192, M=320) exécuté par notre codec en C
`05_benchmark_carte/balle.c`, sur CPU seul de la PYNQ-Z2 (2 fils NEON), avec un encodeur g_a en int8 par canal (poids dans `q8/`).

Ce n'est PAS la chaîne officielle du défi (Aidge → Acetone → LoCoD, avec FPGA) : c'est une expérience indépendante
pour évaluer ce que la qualité 8 permet de atteindre, et un plan de secours.

Résultat mesuré sur la carte (200 images de test, définition officielle des organisateurs) :
durée de compression 0,259 s, taux 8,82 %, score PSNR x SSIM 35,49 (produit des moyennes, SSIM gaussien).
Ces valeurs sont expérimentales ; la mesure sur tout le dataset (`05_benchmark_carte/mesure_q8_complete.sh`) est en cours.
