# Résultats mesurés

## Référence PC – bmshj2018_factorized (CompressAI), 200 images 64×64 du dossier `test`

| Qualité | bpp | Taux | PSNR moyen | Compression | Décompression |
|---|---|---|---|---|---|
| 1 | 0,138 | 174:1 | 25,4 dB* | 3,5 ms | 3,8 ms |
| 3 | 0,314 | 76:1 | 27,6 dB* | 3,3 ms | 3,6 ms |
| 5 | 0,699 | 34:1 | 30,4 dB* | 3,7 ms | 4,2 ms |
| 8 | 2,114 | 11,4:1 | 35,4 dB* | 9,5 ms | 10,5 ms |

\* PSNR calculé à partir de l'erreur moyenne sur les 200 images. En moyennant le PSNR image par image
(`bench_cai.py` actuel) on obtient 28,2 / 30,5 / 33,0 / 37,8 dB. L'écart entre la pire et la meilleure image
est d'environ 23 dB : le modèle ne règle pas son débit selon le contenu.

## Carte PYNQ-Z2 – les 4 convolutions de l'encodeur (150,7 M MAC, convolutions seules)

Conv 5×5, stride 2, float32 : 3→128 (64×64), 128→128 (32×32), 128→128 (16×16), 128→192 (8×8).
GDN, quantification et codage entropique non inclus.

| Version | Encodeur (ms) | M MAC/s |
|---|---|---|
| Naïf, `-O2` (réglage actuel de LoCoD) | 3199 | 47 |
| Naïf, `-O3 -ffast-math` (vectorisation auto) | 1219 | 124 |
| **NEON à la main v1, `-O2`** | **667 – 717** | **210 – 226** |
| NEON v1, `-O3 -ffast-math` | 1251 – 1280 | 118 – 120 |
| NEON v2 (poids pré-rangés, blocs de 16 canaux) | 909 – 968 | 156 – 166 |

Détail par couche (naïf `-O2` → NEON v1 `-O2`) : L1 185 → 30 ms, L2 2240 → 512 ms, L3 559 → 126 ms, L4 210 → 49 ms.

Conclusions :
- NEON v1 en `-O2` est 4,5 à 4,8× plus rapide que le code naïf, avec un résultat identique.
- L'hypothèse « les poids ne tiennent pas dans le cache » n'est pas confirmée : v2 est plus lente que v1.
- Plafond observé vers 220 M MAC/s en float : on arrête l'optimisation CPU en float ici.
- Estimation : l'encodeur seul demande ≈ 0,7 s par image 64×64 sur le CPU, soit environ 200× le temps du PC.

## Programme LoCoD CPU seul (`locod_conv_test`)

Couche 1 (3→128, 64×64) : 156,2 ms par appel sur la carte, checksum 1039,4556 (identique sur PC).

## Export ONNX

- Encodeur `ga.onnx` : image 1×3×64×64 → 1×192×4×4 ; opérateurs `Conv`, `Div`, `Mul`, `Sqrt` ; écart avec PyTorch ≈ 5e-6.
- Décodeur `gs.onnx` : opérateurs `Conv`, `ConvTranspose`, `Mul`, `Sqrt` ; écart ≈ 5e-7.
- Environ 6 Mo chacun (≈ 1,5 M de paramètres en float32).

## Benchmark complet sur la carte (200 images)

Modèle : bmshj2018_factorized, qualité 3. 200 images 64x64 RGB (24 bits/pixel brut), échantillon tiré avec seed 0.
Carte : implémentation C complète (`05_benchmark_carte/balle.c`), float32, NEON, `-O2`, un seul cœur.

| | PC (PyTorch) | Carte (C) |
|---|---|---|
| Octets moyens | 160.8 | 158.3 |
| PSNR moyen (dB) | 30.47 | 30.47 |
| Compression (ms/image) | 3.5 | 922.7 |
| Décompression (ms/image) | 3.7 | 861.8 |
| Bits par pixel | 0.314 | 0.309 |
| Taux de compression | 76.4:1 | 77.6:1 |

- Écart de taille par image : moyen 2.5 octets, max 4 (coder rANS maison vs celui de CompressAI).
- Écart de PSNR par image : moyen 0.000 dB, max 0.027 dB.
- Carte / PC : compression x260 plus lente, décompression x235 plus lente.

### Vérification de justesse
- Image 0 : 0 symbole différent sur 3072, écart max de l'image reconstruite 4.97e-07.
- 200 images : aller-retour de l'entropie OK.

### Répartition du temps (compression, ≈ 923 ms)
- Convolutions : ≈ 670 ms
- GDN + arrondi + rANS : ≈ 250 ms
- Décompression ≈ 862 ms. Total ≈ 1.8 s par image.

### Limites
- Coder rANS écrit à la main (probabilités 16 bits), pas celui de CompressAI.
- Dernière déconvolution complétée à 8 canaux (3 -> 8) pour le NEON.
- Float32, pas de quantification int8, `-O2`, CPU seul (pas de FPGA).
- Le PC mesuré est un CPU x86 avec PyTorch : l'écart de vitesse est un ordre de grandeur, pas une comparaison équitable.

### Pistes
Mesurer le temps par couche, simuler l'int8, choisir les fonctions candidates FPGA (convolutions ≈ 73 % du temps de compression).

## Cinq modèles CompressAI exportés en ONNX (qualité 3, image 64x64)

Détails et usage : `03_export_onnx/README.md`. Millions de multiplications des convolutions :

| Modèle | g_a (encodeur) | g_s (décodeur) | hyper et entropie |
|---|---|---|---|
| bmshj2018-factorized | 150,7 | 150,7 | aucun |
| bmshj2018-hyperprior | 150,7 | 150,7 | h_a 5,6 / h_s 5,6 |
| mbt2018-mean | 150,7 | 150,7 | h_a 5,6 / h_s 22,1 |
| mbt2018 | 324,4 | 324,4 | h_a 9,9 / h_s 22,4 / contexte 29,5 / entropie 16,3 |
| cheng2020-anchor | 653,3 | 1009,8 | h_a 6,0 / h_s 14,0 / contexte 13,1 / entropie 7,2 |

Estimation du temps de convolutions sur la carte (calcul : multiplications divisées par 220 millions par seconde, vitesse mesurée ; ce n'est pas une mesure) :
encodeur complet environ 0,7 s pour bmshj2018-factorized et hyperprior, 0,8 s pour mbt2018-mean, 1,8 s pour mbt2018, 3,2 s pour cheng2020-anchor (décodeur 4,7 s).

Écart ONNX / PyTorch : inférieur à 3e-5 pour tous les sous réseaux.

## Test du FPGA

Détails et procédure : `06_test_fpga/README.md`.

- `fpgautil -b fpga_swapped.bin` : chargé en 68 ms, état `operating`.
- Exemple LoCoD (matvec puis relu_quant) : matvec 217,2 µs, relu_quant 16,0 µs, total 233,2 µs.
- Vérification FPGA contre CPU : OK.
- Ce n'est pas notre modèle : c'est un exemple de test fourni par un camarade.

## Premier test du FPGA sur le modèle factorized (encodeur)

Test du 5 novembre 2026 avec les deux fichiers fournis par les camarades : `fpga.bin` (bitstream, déjà au format attendu par Linux) et `locod-cpu` (programme ARM). Sortie brute : `06_test_fpga/sortie_locod_fpga_factorized.txt`.

D'après les noms de fonctions du programme (`conv_int8`, `conv_tile_*`, `conv0_float`), il fait tourner l'encodeur de `bmshj2018_factorized` : le GDN et la première convolution restent sur le CPU en flottant, les convolutions `conv2/4/6` sont calculées en entiers 8 bits, sur le CPU dans le mode « tout CPU » et sur le FPGA dans le mode « conv sur FPGA ». Les numéros 0, 2, 4, 6 sont les positions des couches dans le réseau (conv0, GDN, conv2, GDN, conv4, GDN, conv6) : 4 convolutions et 3 GDN.

### Résultats

| | Tout CPU | Convolutions sur FPGA | Gain |
|---|---|---|---|
| GDN + conv0 (CPU dans les deux cas) | 505,4 ms | 497,8 ms | non significatif (-1,5 %, bruit de mesure) |
| conv2/4/6 | 704,0 ms | 413,7 ms | x1,70 (-290 ms, -41 %) |
| Encodeur, total | 1209,4 ms | 911,5 ms | x1,33 (-298 ms, -25 %) |
| Latents différents (sur 3072) | 0 | 0 | |
| Écart maximal | 0 | 0 | |

Le FPGA est chargé en 67 ms (une seule fois). Le programme affiche « Résultat FPGA identique bit à bit au CPU : OUI ».

Répartition du temps : en tout CPU, GDN + conv0 pèse 42 % et conv2/4/6 58 %. Avec le FPGA, GDN + conv0 pèse 55 % et conv2/4/6 45 %.

### Calcul par couche (déduit de l'architecture, N = 128, M = 192, filtres 5x5, image 64x64)

| Couche | Rôle | Sortie | Millions de multiplications-additions (MMAC) |
|---|---|---|---|
| conv0 | 3 -> 128 canaux | 32x32 | 9,8 |
| conv2 | 128 -> 128 | 16x16 | 104,9 |
| conv4 | 128 -> 128 | 8x8 | 26,2 |
| conv6 | 128 -> 192 | 4x4 | 9,8 |
| 3 GDN | normalisation (somme sur 128 canaux, racine carrée, division) | 32x32, 16x16, 8x8 | environ 22 |

Ces nombres sont calculés à partir des dimensions du modèle, pas lus dans le programme. Ils donnent :

| Partie | Calcul | Temps | Débit |
|---|---|---|---|
| conv2/4/6 sur CPU (int8) | 140,9 MMAC | 704,0 ms | environ 200 MMAC/s |
| conv2/4/6 sur FPGA | 140,9 MMAC | 413,7 ms | environ 340 MMAC/s |
| GDN + conv0 sur CPU | environ 31,8 MMAC | 505,4 ms | environ 63 MMAC/s |

### Lecture

- **Le FPGA est fiable** : résultat identique bit à bit au CPU, chargement en 67 ms.
- **L'accélération des convolutions est réelle mais modeste** : x1,70, soit environ 340 MMAC/s contre 200 MMAC/s sur CPU. C'est peu pour un FPGA : une grande partie des 414 ms est probablement passée ailleurs que dans le calcul (copie des données dans la mémoire de l'accélérateur, découpage en tuiles, attente). À confirmer avec les camarades.
- **Le goulot est maintenant le GDN et conv0** : 498 ms sur 911 ms (55 %). La loi d'Amdahl donne la limite : même avec des convolutions instantanées, l'encodeur ne descendrait pas sous 498 ms, soit un gain maximal de x2,43. Avec des convolutions deux fois plus rapides que sur le FPGA actuel (207 ms), le total serait d'environ 705 ms, soit x1,72.
- **GDN + conv0 tourne à environ 63 MMAC/s**, le niveau d'un code C simple sans NEON mesuré en octobre (environ 63 MMAC/s, contre environ 220 MMAC/s avec NEON). Si cette partie atteignait la vitesse NEON, elle prendrait environ 145 ms et le total environ 560 ms (x2,2 par rapport au tout CPU), sans modifier le FPGA. Estimation à vérifier : les racines carrées et les divisions du GDN se vectorisent moins bien que des convolutions, le gain réel sera plus faible.
- **Comparaison avec notre référence** (`05_benchmark_carte`, 911 ms par image en compression complète, flottant 32 bits, NEON) : les deux chiffres sont proches mais ne mesurent pas la même chose (voir limites).

### Limites

- Une seule image (3072 latents vérifiés), une seule exécution : pas de moyenne ni d'écart entre exécutions. Les chiffres au dixième de milliseconde donnent une fausse impression de précision.
- Seul l'encodeur est mesuré (pas le codage rANS ni le décodeur), alors que notre référence de 911 ms inclut le codage entropique. Les convolutions 2, 4 et 6 sont en int8 dans ce test, en flottant 32 bits dans notre référence : la précision n'est pas la même.
- « 0 latent différent » compare le FPGA au CPU en int8, pas au modèle en flottant. La perte de qualité due à l'int8 par rapport au flottant n'est pas mesurée ici (l'étude sur PC prévoit environ 1,4 dB pour l'int8 complet) : il faudra le PSNR et le taux de compression sur les 200 images avec le FPGA dans la chaîne complète (encodeur FPGA, codage rANS, décodeur).
- Le rôle exact de chaque fonction est déduit des noms dans le programme, et le nombre de MMAC par couche de l'architecture : à confirmer avec les camarades.

### Pistes

- Répéter la mesure (au moins 10 fois) et donner la moyenne et l'écart.
- Optimiser le GDN et conv0 sur le CPU (NEON) : gain le plus rapide.
- Comprendre où part le temps des 414 ms du FPGA (transferts, tuiles) et le réduire.
- Brancher le FPGA dans le banc de test (`05_benchmark_carte`) pour mesurer qualité et taux de compression sur les 200 images, et accélérer le décodeur.

## Comparaison des 5 modèles à débit égal et à qualité égale

Script : `01_compressai/courbes_modeles.py` (mesures dans `01_compressai/courbes_modeles.csv`, graphique `01_compressai/courbes_modeles.png`).
100 images 64x64 du jeu de test, niveaux de qualité 1 à 8 (1 à 6 pour cheng2020_anchor). Débit réel après codage entropique, PSNR après décompression.

### Mesures (débit en bits par pixel, PSNR en dB)

| Qualité | factorized | hyperprior | mbt2018_mean | mbt2018 | cheng2020_anchor |
|---|---|---|---|---|---|
| 1 | 0,141 / 28,17 | 0,177 / 28,34 | 0,169 / 28,41 | 0,164 / 28,69 | 0,193 / 29,10 |
| 2 | 0,214 / 29,29 | 0,261 / 29,53 | 0,251 / 29,68 | 0,251 / 29,88 | 0,272 / 30,29 |
| 3 | 0,322 / 30,41 | 0,387 / 30,83 | 0,373 / 30,96 | 0,368 / 31,18 | 0,366 / 31,39 |
| 4 | 0,491 / 31,71 | 0,559 / 32,28 | 0,544 / 32,35 | 0,541 / 32,58 | 0,536 / 33,08 |
| 5 | 0,720 / 32,97 | 0,774 / 33,56 | 0,801 / 33,95 | 0,819 / 34,12 | 0,734 / 34,39 |
| 6 | 1,108 / 34,65 | 1,115 / 35,26 | 1,098 / 35,43 | 1,109 / 35,55 | 0,976 / 35,62 |
| 7 | 1,571 / 36,13 | 1,520 / 36,80 | 1,500 / 36,99 | 1,527 / 37,10 | |
| 8 | 2,163 / 37,85 | 2,011 / 38,49 | 1,955 / 38,48 | 1,976 / 38,47 | |

### Qualité (PSNR en dB) à débit égal

| Débit (bpp) | 0,20 | 0,30 | 0,40 | 0,50 | 0,70 | 1,00 |
|---|---|---|---|---|---|---|
| Taux de compression | 120:1 | 80:1 | 60:1 | 48:1 | 34:1 | 24:1 |
| bmshj2018_factorized | 29,07 | 30,18 | 31,01 | 31,76 | 32,86 | 34,18 |
| bmshj2018_hyperprior | 28,66 | 29,93 | 30,94 | 31,78 | 33,12 | 34,68 |
| mbt2018_mean | 28,89 | 30,20 | 31,18 | 31,99 | 33,32 | 34,94 |
| mbt2018 | 29,18 | 30,42 | 31,44 | 32,25 | 33,46 | 35,02 |
| cheng2020_anchor | 29,21 | 30,62 | 31,73 | 32,72 | 34,17 | |

### Débit (bpp) nécessaire à qualité égale, et économie par rapport à bmshj2018_factorized

| PSNR visé | 30 dB | 32 dB | 34 dB | 36 dB |
|---|---|---|---|---|
| bmshj2018_factorized | 0,283 | 0,544 | 0,958 | 1,531 |
| bmshj2018_hyperprior | 0,307 (−8 %) | 0,526 (3 %) | 0,862 (10 %) | 1,310 (14 %) |
| mbt2018_mean | 0,281 (1 %) | 0,502 (8 %) | 0,810 (15 %) | 1,245 (19 %) |
| mbt2018 | 0,262 (7 %) | 0,470 (14 %) | 0,797 (17 %) | 1,230 (20 %) |
| cheng2020_anchor | 0,253 (11 %) | 0,427 (21 %) | 0,675 (30 %) | |

### Lecture

- Autour de 30 dB et 0,3 bit par pixel (le niveau de qualité 3 du banc de test), `bmshj2018_factorized` est presque aussi bon que `bmshj2018_hyperprior` et `mbt2018_mean`
  (écart de moins de 0,3 dB ; le hyperprior est même moins bon à bas débit).
- Les modèles plus lourds gagnent surtout à plus haute qualité. À 30 dB : mbt2018 −7 % d'octets, cheng2020_anchor −11 %.
- Coût de calcul (voir plus haut) : mbt2018 ×2,4 et cheng2020_anchor ×5,7 par rapport à factorized. Sur la carte, ce n'est pas rentable à ce niveau de qualité.
- Choix retenu pour la suite : `bmshj2018_factorized`, le plus léger et le plus simple (pas d'hyper-réseau ni de contexte).

### Limites

- Images de 64x64 : les modèles ont été entraînés sur de grandes images, et les hyper-réseaux travaillent ici sur un hyper-latent de 1x1. Cela désavantage probablement les modèles à hyper-réseau.
- Le PSNR ne mesure pas tout (une métrique perceptive pourrait classer les modèles autrement).
- Interpolation linéaire entre peu de niveaux de qualité : les pourcentages sont approximatifs. 100 images seulement.

## Quantification entière (int8) du modèle bmshj2018_factorized, simulée sur PC

Question : si les convolutions de l'encodeur et du décodeur travaillent en entiers (comme sur le FPGA), combien de qualité et de débit perd-on ? Script : `01_compressai/quantif_int8.py`, résultats bruts dans `01_compressai/quantif_int8.csv`.

### Méthode

- Modèle `bmshj2018_factorized`, qualité 3, 100 images 64x64 : 20 pour calibrer les échelles, 80 pour mesurer (images différentes).
- Quantifiés : les poids et les entrées des 8 couches de convolution (`g_a` et `g_s`). Restent en flottant, comme sur la chaîne cible : les GDN / IGDN, les biais, le modèle d'entropie et le codage rANS.
- Quantification symétrique simulée (on arrondit sur la grille entière puis on revient en flottant : mêmes valeurs qu'un calcul entier suivi d'un rescale). Poids : une échelle par canal de sortie. Entrées : une échelle par couche, au percentile 99,99 % sur les images de calibration.
- Débit estimé par la somme des -log2 des vraisemblances, ce qui revient au débit du codeur rANS à quelques octets d'en-tête près.

### Résultats

| Variante | PSNR (dB) | Perte PSNR | Débit (bpp) | Variation débit | Symboles différents |
|---|---|---|---|---|---|
| float (référence) | 30,25 | +0,00 | 0,312 | +0,0 % | 0,00 % |
| poids 8 bits | 30,16 | -0,09 | 0,313 | +0,4 % | 0,46 % |
| poids 8 + entrées 8 (int8) | 28,85 | -1,40 | 0,312 | -0,1 % | 1,13 % |
| poids 6 + entrées 8 | 27,89 | -2,36 | 0,323 | +3,5 % | 2,35 % |
| poids 4 + entrées 8 | 17,51 | -12,74 | 0,457 | +46,5 % | 9,78 % |
| poids 8 + entrées 6 | 27,18 | -3,07 | 0,332 | +6,4 % | 3,20 % |
| poids 6 + entrées 6 | 26,52 | -3,74 | 0,349 | +11,8 % | 4,19 % |
| poids 4 + entrées 4 | 11,82 | -18,43 | 0,527 | +69,1 % | 14,09 % |

Poids des convolutions : 11,55 Mo en float32, 2,89 Mo en int8 (2 886 400 paramètres).

### Lecture

- Les poids en 8 bits seuls ne coûtent presque rien (-0,09 dB, débit +0,4 %) : le stockage des poids peut passer de 11,55 à 2,89 Mo sans perte visible.
- La perte de l'int8 complet (poids et entrées) est de 1,40 dB, soit 4,6 % du PSNR. Elle vient des entrées (activations) : poids 8 bits seuls, -0,09 dB ; en ajoutant les entrées 8 bits, -1,31 dB de plus. Le débit ne bouge pas (0,312 bpp), donc le coût est entièrement de la distorsion.
- 8 bits est un seuil net : à 6 bits la perte passe à 2,4 à 3,7 dB et le débit augmente, à 4 bits le modèle s'effondre (-12,7 à -18,4 dB). Il ne faut pas descendre sous 8 bits sans réentraîner le modèle.
- Pour le FPGA : un calcul int8 est viable (le modèle reste utilisable à 28,85 dB, pour un débit identique), au prix d'environ 1,4 dB par rapport au flottant.

### Limites

- Simulation sur PC : les valeurs sont celles d'un calcul entier, mais ni les largeurs d'accumulation (int32) ni les arrondis de rescale exacts du FPGA ne sont reproduits. L'écart avec le matériel est attendu faible, à confirmer par la mesure.
- Une seule qualité (3), un seul modèle, 80 images 64x64 pour la mesure.
- Les échelles des entrées sont par couche (une valeur par couche), une échelle par canal ou un autre percentile pourraient réduire la perte, non testé.
- Pas d'entraînement tenant compte de la quantification (QAT) : c'est la piste habituelle pour retrouver la perte, non testée.

### Pistes

- Repérer la ou les couches qui perdent le plus et les garder en 16 bits ou en flottant (les convolutions qui concentrent les 1,3 dB).
- Tester une échelle par canal pour les entrées, le percentile 99,9 % ou le maximum.
- Mesurer d'autres niveaux de qualité (1 à 8) et le modèle `bmshj2018_hyperprior`.

## Exemples visuels avant / après compression

![Original, image reconstruite et carte des erreurs, 3 images](visuel_images.png)

Script : `01_compressai/visuel_images.py` (compression et décompression réelles avec codage rANS, `python visuel_images.py 3`). Modèle `bmshj2018_factorized`, qualité 3, 3 images 64x64 tirées au hasard dans le jeu de test.

| Image | Octets | Taux de compression | PSNR |
|---|---|---|---|
| GSFC_20171208_Archive_e000607_011 | 124 | 99,1:1 | 31,60 dB |
| PIA21073_013 | 128 | 96,0:1 | 31,67 dB |
| GSFC_20171208_Archive_e000256_009 | 328 | 37,5:1 | 22,29 dB |

### Lecture

- Les deux premières images sont douces (dégradés, grandes zones peu texturées) : elles se compressent à environ 100:1 et gardent leur forme générale. Ce qui disparaît est la texture fine, d'où l'aspect lissé visible dans la colonne du milieu et les erreurs diffuses dans la carte des erreurs.
- La troisième est un champ d'étoiles, plein de petits détails isolés : elle coûte plus de 2,5 fois plus d'octets et la qualité chute à 22,3 dB. Les étoiles les plus brillantes sont reconnaissables, beaucoup de points faibles sont fondus ou déplacés, et l'erreur est répartie sur toute l'image.
- La qualité dépend donc fortement du contenu de l'image : la moyenne de 30,47 dB (200 images) cache des images à 22 dB et d'autres à plus de 31 dB.

### Limites

Trois images seulement, tirées au hasard (graine fixe) : c'est une illustration, pas une mesure statistique. Les statistiques sont dans le tableau des 200 images plus haut.

## Images reconstruites par la carte (4 images du lot de 200)

![Original, image reconstruite par la carte et carte des erreurs, 4 images](visuel_carte.png)

Banc lancé en une commande (`bash lancer_banc.sh 200`), le 5 novembre 2026. Les images reconstruites sont celles produites **par le programme C sur la PYNQ-Z2** (CPU seul, `bmshj2018_factorized` qualité 3). Les quatre images sont choisies par `05_benchmark_carte/visuel_carte.py` : la mieux reconstruite, la moins bien reconstruite et deux intermédiaires (classement par PSNR).

| Image | Octets | Taux de compression | PSNR | Ce qu'on voit |
|---|---|---|---|---|
| 149 | 70 | 175,5:1 | 40,48 dB | presque noire, erreur quasi invisible |
| 157 | 87 | 141,2:1 | 33,09 dB | étoiles faibles perdues, étoiles brillantes conservées |
| 38 | 189 | 65,0:1 | 28,05 dB | formes conservées, halos adoucis, couleurs légèrement modifiées |
| 22 | 429 | 28,6:1 | 17,85 dB | champ d'étoiles dense : texture remplacée, erreur sur toute l'image |

Résultat du banc sur les 200 images, repris du tableau de comparaison :

| | PC | Carte (C, CPU seul) |
|---|---|---|
| Octets moyens | 160,8 | 158,3 |
| Taux de compression | 76,4:1 | 77,6:1 |
| PSNR moyen | 30,47 dB | 30,47 dB |
| Compression (ms / image) | 3,5 | 911,1 |
| Décompression (ms / image) | 3,7 | 862,0 |

Écart carte contre PC : taille 2,5 octets en moyenne (4 au maximum), PSNR 0,000 dB en moyenne (0,027 dB au maximum). La carte est environ 257 fois plus lente en compression et 235 fois en décompression.

### Lecture

- Plus une image contient de détails fins (étoiles, texture), plus elle coûte d'octets et plus la qualité baisse : de 70 octets à 40,5 dB jusqu'à 429 octets à 17,9 dB. La moyenne de 30,47 dB cache donc de grandes différences d'une image à l'autre.
- Sur les images difficiles, le modèle ne retrouve pas les détails : il les remplace par une texture plausible mais différente (image 22), d'où le PSNR très bas alors que l'image reste reconnaissable.
- Le temps de calcul est le même pour toutes les images (environ 0,9 s dans chaque sens), car le réseau fait toujours les mêmes opérations quelle que soit l'image. L'accélération visée par le FPGA est donc identique pour tout le jeu.

### Limites

- Quatre images sur 200, choisies pour montrer l'étendue des résultats : ce n'est pas un échantillon représentatif, les statistiques sont dans le tableau des 200 images.
- Les images affichées sont arrondies à 8 bits (le PSNR du tableau est calculé sur la sortie flottante), l'écart est négligeable.
- Les temps affichés sur le visuel sont ceux mesurés sur la carte pour chaque image : ils sont pratiquement identiques d'une image à l'autre (911 ms et 862 ms arrondis aux millisecondes).


## Second test FPGA : accélérateur conv0 et nouveau `locod-cpu` (5 novembre 2026)

Programme et bitstream des camarades (`locod-cpu 2`, `fpga 2.bin` ; l'accélérateur `ga_conv0_tile` traite conv0 seule, en 1024 appels par image). Mesure sur 3 images 64x64 de notre jeu de test, comparées à la sortie flottante de `g_a` calculée par PyTorch.

| Image | Temps carte (s) | Écart max | Latents arrondis différents |
|---|---|---|---|
| 0 | 133,9 | 0,000 | 0 / 3072 |
| 1 | 133,9 | 0,000 | 0 / 3072 |
| 2 | 133,9 | 0,000 | 0 / 3072 |

| Configuration (encodeur seul, 1 image) | Temps |
|---|---|
| `balle` CPU float, NEON | 911 ms |
| `locod-cpu` tout CPU | 1209 ms |
| Premier design : conv2/4/6 sur FPGA | 911 ms (×1,33) |
| Export Acetone brut (C naïf, CPU) | 4346 ms |
| **Second design : conv0 sur FPGA** | **133 900 ms (≈ ×110 plus lent)** |

Lecture : le calcul sur FPGA est exact, mais le coût fixe par appel (≈ 131 ms pour 1024 appels, constant à 10 ms près, forte part de temps système) annule tout gain ; conv0 ne pèse d'ailleurs que 9,8 MMAC sur ≈ 150 pour l'encodeur. Pistes : réduire le nombre d'appels, pipeliner la tuile, comprendre l'attente côté CPU, ou revenir à conv2/4/6 (≈ 140 MMAC). La précision de la comparaison de justesse : la référence est la sortie flottante brute de `g_a` (sans médiane ni arrondi), contrairement à `check.bin`.

## Idée d'optimisation : affinage du modèle sur notre dataset (résultats préliminaires)

Idée : le modèle CompressAI a été entraîné sur d'autres images ; comme notre dataset est l'environnement de travail unique, on peut affiner ses poids dessus sans toucher à l'architecture. Script : `08_affinage/affiner.py`.

### Méthode

- Dataset : 10 880 images 64x64, découpées par image (graine fixe) : 9 792 pour l'entraînement, **1 088 réservées** (jamais vues pendant l'entraînement) pour une mesure honnête.
- Modèle de départ : `bmshj2018_factorized`, qualité 3, pré-entraîné. Architecture inchangée (seuls les poids et les paramètres du modèle d'entropie changent).
- Perte : λ · 255² · MSE + débit, λ = 0,0067 (valeur de CompressAI pour la qualité 3). Adam, pas d'apprentissage 1e-5 avec décroissance en cosinus, 20 époques, morceaux de 64x64, lots de 32. Les poids retenus sont ceux de la meilleure perte sur le jeu réservé.
- Matériel : GPU RTX 3060 portable (6 Go), environ 22 s par époque, soit environ 7 minutes en tout.
- Mesure : images entières (bords répliqués jusqu'à un multiple de 64), débit estimé par la somme des -log2 des vraisemblances, PSNR sur l'image reconstruite.

### Résultats

| Modèle | Jeu | PSNR (dB) | Débit (bpp) |
|---|---|---|---|
| origine | entraînement (200 images) | 30,86 | 0,286 |
| affiné | entraînement (200 images) | 31,01 | 0,278 |
| origine | réservé (1 088 images) | 30,44 | 0,299 |
| affiné | réservé (1 088 images) | 30,58 | 0,291 |

Gain sur le jeu réservé : **+0,14 dB et -2,7 % de débit** (sur l'entraînement : +0,15 dB, -2,8 %).

### Lecture

- Les gains sur le jeu réservé et sur l'entraînement sont presque identiques : **pas de mémorisation**, l'adaptation est solide.
- Le gain est faible : le modèle de départ est déjà bien adapté à des images de cette taille. La perte réservée passe de 0,6836 (époque 1) à 0,6726 (époque 20) et se stabilise vers l'époque 15 ; cela dit, un pas d'apprentissage plus grand ou plus d'époques pourraient aller un peu plus loin (non testé).
- À comparer à la perte due à l'int8 : -1,40 dB (étude de quantification ci-dessus), soit dix fois plus que le gain de l'affinage. **Un entraînement conscient de la quantification (QAT, int8) est la piste la plus rentable pour le FPGA** : il pourrait récupérer une partie de ces 1,4 dB.
- Coût en aval : de nouveaux poids imposent de refaire l'export (Aidge / Acetone), de régénérer `locod-cpu` et le bitstream (les poids y sont intégrés). Pour un gain de 0,14 dB, cela ne vaut la peine que si on le fait en même temps qu'une autre modification des poids (par exemple le QAT).

### Limites

- Un seul niveau de qualité (3), un seul pas d'apprentissage, une seule graine de découpage.
- Débit estimé (somme des -log2 des vraisemblances), pas le débit réel du codeur rANS (écart de quelques octets par image).
- Le jeu réservé fait partie du même dataset : le gain pour des images d'une autre origine n'est pas mesuré.
- Les poids affinés (`08_affinage/finetuned_q3.pth`, environ 12 Mo) ne sont pas dans le dépôt.

### Pistes

- Tester un pas d'apprentissage plus grand (1e-4) et plus d'époques.
- Entraînement conscient de la quantification int8 (QAT), puis mesure sur FPGA.
- Mêmes mesures pour les autres niveaux de qualité, si le choix de qualité change.

## Tests de `locod-cpu 3` à `6` : encodeur int8, CPU et FPGA (5 et 6 novembre 2026)

Chaque version enchaîne quatre configurations : **A** flottant tout CPU (équivalent Aidge), **B** int8 CPU seul, **C** int8 FPGA seul (accélérateurs conv2/4/6 de `fpga 3.bin`), **D** int8 FPGA + CPU. Image 64x64, 2 cœurs, bitstream à 100 MHz. Résultats bruts : `05_benchmark_carte/locod_data/`.

### Évolution des temps de l'encodeur g_a (ms)

| Version | A | B (CPU int8) | C (FPGA seul) | D (FPGA + CPU) | Mesure |
|---|---|---|---|---|---|
| `locod-cpu 3` | 536,7 | 312,9 | 389,3 | 246,6 | 3 séries |
| `locod-cpu 4` | 377,6 | 137,4 | 355,6 | 141,2 | 6 images |
| `locod-cpu 6` | 294,4 | **79,3** | 331,3 | 80,9 | 6 images, min 79,2 / max 79,5 |

Le B passe de 313 à 79 ms entre les versions 3 et 6 (×3,9). Le désassemblage des binaires montre pourquoi : `locod-cpu 3` contient 8 instructions `vmlal.s16` (NEON), `locod-cpu 4` et `5` en contiennent 200 dans le travailleur de tuiles (`travailleur_cpu`), et `locod-cpu 6` ajoute `vmull.s8` / `vmlal.s8` / `vpadal`, `conv0_int16` et des tables pour la GDN.

### Temps par couche du CPU int8 (B, 2 fils)

| Poste | `locod-cpu 4` | `locod-cpu 6` |
|---|---|---|
| conv0 | 23,1 | 5,1 |
| GDN | 19,5 | 17,1 |
| quantification | 3,3 | 4,9 |
| conv2 | 71,3 | 40,0 |
| conv4 | 17,8 | 10,5 |
| conv6 | 2,5 | 1,5 |
| **Total** | **137,4** | **79,3** |

Un fil seul : 264,0 ms (v4), 145,9 ms (v6) ; les 2 cœurs donnent un gain de ×1,84. Durée d'une tuile sur CPU : 1,10 ms (v4), 0,62 ms (v6). Avec la version 6, conv2 tourne à environ 2,6 GMAC/s (105 MMAC en 40 ms), proche du plafond NEON estimé du Cortex-A9 (environ 2 MAC par cycle et par cœur) : il reste peu à gagner sur les convolutions par le code. Les postes à travailler sont la GDN (22 % du temps) et la quantification.

### Le FPGA n'apporte aucun gain

- Un accélérateur prend 4,24 ms par tuile seul, mais 7,21 ms quand les quatre tournent ensemble (C). Le banc de la version 6 le confirme : 6,95 ms pour 4 tuiles, soit un gain de ×2,4 et non ×4 (cause probable : mémoire ou bus partagé, non vérifiée).
- Les 4 accélérateurs offrent environ 18 % du débit des 2 cœurs (0,58 tuile/ms contre 3,2 tuiles/ms).
- La préparation et la copie des tuiles ne sont pas le problème (20 à 34 ms sur plus de 300) : c'est le calcul de l'accélérateur qui est lent (environ 1,15 MAC par cycle à 100 MHz, avec 0,86 MMAC par tuile en moyenne, valeur estimée).
- En D, 5 à 30 tuiles sur 164 vont au FPGA et le temps ne baisse pas (80,9 contre 79,3 ms).
- Pour qu'un FPGA aide, il faudrait un accélérateur au moins 5 fois plus rapide (plus de MAC en parallèle) et un meilleur accès mémoire.

### Qualité (6 images du dataset, tirage fixe)

| | PyTorch | Carte |
|---|---|---|
| PSNR moyen | 25,14 dB | 25,09 dB (−0,05 dB) |
| Symboles différents | | 16 à 34 sur 3 072 (0,5 à 1,1 %) |

B, C et D sont identiques bit à bit sur toutes les images. Les 6 images tirées au hasard sont plus difficiles que la moyenne du dataset (30,5 dB sur 200 images). Le programme n'écrit que les 53 canaux actifs sur 192 ; la correspondance avec PyTorch est retrouvée par appariement monotone (validé : écart de contrôle identique).

### Limites

- Un seul bitstream (`fpga 3.bin`) et une seule taille d'image (64x64). Les temps de la version 3 viennent de 3 lancements ; ceux des versions 4 et 6 de 6 images.
- Les débits en GMAC/s sont calculés avec les MAC théoriques de chaque couche (conv0 9,8 ; conv2 104,9 ; conv4 26,2 ; conv6 9,8 M) : la carte ne calcule peut-être que les canaux actifs, ce qui change les chiffres de conv6.
- Aucune mesure d'énergie pour l'instant (`09_energie/` : script prêt, wattmètre nécessaire).
- La carte n'a pas de réglage de fréquence (pas de `cpufreq`, 2 cœurs à 650 MHz), est inactive à 95 % et sans processus gênant : aucun gain à attendre côté système.

## Entraînement conscient de l'int8 (QAT) (6 novembre 2026)

Script : `08_affinage/affiner_qat.py`. Il simule l'int8 (poids par canal, entrées par couche) pendant l'entraînement, sur le même découpage 90 / 10 par image que l'affinage. Jeu réservé de 1 088 images.

| Modèle | PSNR (dB) | Débit (bpp) |
|---|---|---|
| flottant d'origine | 30,44 | 0,299 |
| int8 sans entraînement | 27,90 | 0,293 |
| **int8 après QAT** (10 époques, échelles d'entraînement) | **29,42** | **0,289** |
| flottant avec poids QAT | 29,78 | 0,296 |

Lecture : l'entraînement récupère environ 1,5 dB en int8 (perte de 2,54 dB à 1,02 dB par rapport au flottant), avec un débit un peu plus bas. Un premier lancement a divergé à cause d'un gradient faux sur les valeurs saturées (corrigé). Un second lancement recalibrait les échelles en fin d'entraînement, ce qui faisait retomber le résultat à 28,38 dB : la recalibration a été supprimée, les échelles d'entraînement sont exportées. Le tableau ci-dessus est celui d'un lancement complet avec le script corrigé (3 000 pas, environ 3 minutes sur RTX 3060).

Limites : perte int8 de 2,54 dB ici contre 1,40 dB dans l'étude de `quantif_int8.py` (jeux de calibration et de mesure différents : à rapprocher) ; le schéma de quantification (échelle par canal pour les poids, par couche pour les entrées) doit être confirmé avec celui de la chaîne Acetone / LoCoD ; de nouveaux poids imposent un nouvel export, `locod-cpu` et bitstream ; aucun test de ces poids sur la carte.

## Notre code `balle.c` : deux cœurs et noyaux int8 avec les poids QAT (6 novembre 2026)

`balle.c` est notre implémentation complète sur la carte (encodeur g_a, codage rANS, décodeur g_s), recompilable sans l'équipe (Docker `sdk_pynqz2`). Deux optimisations, mesurées sur la carte, 50 images 64x64 du dossier test (tirage fixe), un lancement par ligne :

| Configuration | Compression | Décompression | Octets moyens | PSNR moyen |
|---|---|---|---|---|
| flottant, 1 fil (référence) | 907,1 ms | 863,0 ms | 163,3 | 30,51 dB |
| flottant, 2 fils | 439,3 ms | 425,4 ms | 163,3 | 30,51 dB |
| **int8 (poids QAT), 2 fils** | **206,1 ms** | **202,6 ms** | 157,4 | 29,80 dB |

Gain total : ×4,4 en compression, ×4,3 en décompression. PC (CompressAI, flottant d'origine) : 165,8 octets, 30,51 dB, 3,7 ms ; modèle QAT en flottant sur PC : 163,5 octets, 29,91 dB.

### Ce qui a été fait

- **Deux cœurs** (`BALLE_THREADS=2`) : chaque couche est coupée en deux moitiés de lignes de sortie. Résultat identique bit à bit à un fil (octets, PSNR, symboles).
- **Noyaux int8** (`BALLE_INT8=int8.bin`) : convolutions et déconvolutions de g_a et g_s en entiers 8 bits (NEON, `vmlal_lane_s16`, accumulation 32 bits), GDN et codage rANS en flottant. Même calcul que la fausse quantification de `08_affinage/affiner_qat.py` (poids par canal de sortie, entrées par couche). Les poids viennent du QAT (`qat_q3.pth` pour la GDN, les biais et les tables du codeur entropique ; `qat_q3_int8.npz` pour les convolutions).
- Validation sur PC (`test_balle_int8.py`, modèle aléatoire) : 0 symbole différent de la référence numpy sur l'encodeur ; décodeur identique couche par couche (erreur relative 1e-7) ; un fil et deux fils identiques.

### Lecture

- Aller-retour complet (compression + décompression) : 409 ms par image, soit environ 2,4 images par seconde, au lieu de 1 770 ms (0,56 image par seconde).
- Sur l'image 0, 11 symboles sur 3 072 diffèrent du modèle QAT en flottant et l'image reconstruite s'écarte de 2,6e-2 au maximum : c'est l'effet normal de l'int8. Sur les 50 images, la carte donne 29,80 dB contre 29,91 dB pour le modèle QAT en flottant sur PC (-0,11 dB).
- Face au modèle d'origine, -0,71 dB et -3,6 % d'octets : ce n'est pas le même point de fonctionnement (le QAT perd 0,6 dB en flottant, voir la section QAT), donc ce n'est pas une perte à débit égal.

### Limites

- Un lancement par configuration, 50 images ; les temps du flottant à 1 fil (907,1 ms) et du banc initial (922,7 ms sur 200 images) diffèrent de 1,7 %.
- Le chronométrage ne détaille pas les étapes : on ne sait pas encore la part de la GDN flottante, du codage rANS et des copies dans les 206 ms. Le suspect principal est la GDN (racine carrée et division scalaires, multiplication de matrice 128x128 par pixel).
- Le noyau int8 n'a pas été comparé sur la carte au même modèle en flottant avec les mêmes poids QAT.
- Poids du QAT : `qat_q3.pth` et `board_data_qat/` ne sont pas versionnés (voir `.gitignore`).

## `locod-cpu 7` et `fpga 4.bin` (6 novembre 2026)

Nouveau circuit (1 259 562 octets différents de `fpga 3.bin`) et nouveau programme : seule conv2 est sur le FPGA, avec 2 accélérateurs et les poids de conv2 chargés une seule fois dans le FPGA (34,1 ms), GDN et quantification fusionnées (deux variantes, choix automatique). Moyennes sur 6 images, mêmes images que les versions 4 et 6 :

| Configuration | `locod-cpu 6` | `locod-cpu 7` |
|---|---|---|
| A. flottant, tout CPU | 294,4 ms | 294,0 ms |
| B. int8, CPU seul | 79,3 ms | 80,8 ms (79,7 à 84,8) |
| C. conv2 sur FPGA seul | 331,3 ms | **109,0 ms** (108,8 à 109,3) |
| **D. conv2 sur FPGA + CPU** | 80,9 ms | **74,2 ms** (72,5 à 76,2) |

Les latents sont identiques à ceux de la version 6 (mêmes PSNR, mêmes nombres de symboles différents) : aucune perte de qualité. B, C et D restent identiques bit à bit.

### Diagnostic (image 0)

| Mesure | Valeur |
|---|---|
| conv2 / conv4 / conv6, B | 39,8 / 14,8 / 1,5 ms |
| conv2 / conv4 / conv6, C (FPGA seul sur conv2) | 70,0 / 10,0 / 1,6 ms |
| conv2 / conv4 / conv6, D | 35,8 / 11,2 / 1,7 ms |
| préparation et copie des tuiles (C) | 1,5 ms ; attente du FPGA 63,7 ms |
| B : conv0 ; GDN + quantification | 5,3 ms ; 23,4 ms (GDN exacte du mode A : 17,3 ms) |
| GDN + quantification, couche 1 | rapide 16,03 ms, exacte 30,97 ms : rapide retenue |
| tâche de 64 canaux | CPU 2,66 ms par fil, FPGA 4,33 ms par accélérateur (2 en parallèle) |
| banc FPGA (conv2, 64 canaux) | 1 accélérateur seul 3,83 ms ; 2 ensemble 4,49 ms pour 2 tâches |
| B sur 1 fil | 155,6 ms (conv0 + GDN 51,6 ; conv2/4/6 104,0) |

### Lecture

- **Première fois que le FPGA aide** : D (74,2 ms) bat le CPU seul (80,0 ms hors image 0, soit -7 %) et le meilleur résultat précédent (79,3 ms).
- Une tâche sur le FPGA est maintenant 1,44 fois plus lente que sur un cœur CPU (3,83 contre 2,66 ms), contre environ 6,8 fois avec la version 6. Deux accélérateurs vont 1,7 fois plus vite qu'un seul : le goulot de la mémoire partagée semble levé.
- Sur conv2, le FPGA seul fait 70 ms contre 39,8 ms au CPU. Avec un partage idéal, on attendrait environ 25 ms ; D mesure 35,8 ms avec 40 tuiles au FPGA sur environ 46 idéales. L'écart vient peut-être d'une contention mémoire entre CPU et FPGA (hypothèse non vérifiée).
- **Le CPU seul n'a pas progressé** : B est à 80,0 ms contre 79,3 ms, et sur un fil la partie « conv0 + GDN » passe de 41,8 à 51,6 ms. La GDN fusionnée de la version 7 est plus lente en CPU seul que celle de la version 6.

### Limites

- Une seule série de 6 images, une seule exécution de chaque configuration par image ; l'image 0 est plus lente (84,8 ms en B) : premier passage.
- Les 34,1 ms de chargement des poids sont payés une fois par exécution du programme, pas par image ; sur une seule image, ils comptent.
- Le diagnostic détaillé n'est affiché que pour l'image 0.


## locod-cpu 8 avec fpga 4.bin (6 novembre 2026, 6 images, encodeur g_a)

| Configuration | v7 | v8 | Écart |
|---|---|---|---|
| A. flottant, tout CPU | 294,0 ms | 294,0 ms | 0 |
| B. int8, CPU seul | 80,8 ms | **71,9 ms** | −11 % |
| C. int8, conv2 sur FPGA seul | 109,0 ms | 101,2 ms | −7 % |
| D. int8, FPGA + CPU | 74,2 ms | **65,1 ms** | −12 % |

- Détail B : conv0 + GDN ≈ 20,3 ms (v7 ≈ 25 ms), conv2/4/6 ≈ 51,5 ms (v7 ≈ 56 ms).
- D : 120 à 128 tuiles sur CPU, 36 à 44 sur FPGA (sur 164) ; la part du FPGA reste d'environ un quart.
- B, C et D restent identiques bit à bit ; qualité inchangée : PSNR carte 25,09 dB contre 25,14 dB PyTorch, 27,2 symboles différents sur 3072.
- Gain du FPGA (D contre B) : 6,8 ms (9 %), comme en v7 (6,6 ms).
- Progression de l'encodeur sur la carte : 313 ms (v3, B) puis 137 (v4), 79 (v6), 72 (v8) ; avec FPGA : 247 (v3, D) puis 65 (v8).
- Notre `balle.c` (codec complet, 2 fils, int8 QAT) : encodeur 145 ms, dont convolutions 103 ms et GDN 38 ms. Les cibles données par v8 : convolutions ≈ 51 ms, conv0 + GDN ≈ 20 ms.

Sortie complète : `05_benchmark_carte/locod_data/archives/locod8_fpga4_6images_sortie_complete.txt`.
