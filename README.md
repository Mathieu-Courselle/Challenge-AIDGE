# Challenge AIDGE – DEEPGREEN

Compression d'images par réseau de neurones (modèle de J. Ballé) sur carte **PYNQ-Z2**, avec la chaîne
**Aidge → Acetone → LoCoD** (Viveris / CNES). Mesures demandées : vitesse de compression, taux de compression, taux de perte.

## L'équipe

Nous sommes une équipe de quatre : **Hugo Peltier**, **Candice Glucina**, **Mathieu Courselle** et **Lucas Minaberry**.
Nous portons ensemble la chaîne de compression d'images d'Aidge jusqu'à la carte PYNQ-Z2 : le modèle et sa référence sur PC,
l'export et le passage dans Aidge / Acetone / LoCoD, le matériel FPGA, et les mesures sur la carte (vitesse, taux de compression, perte).

![L'équipe DEEPGREEN avec la carte PYNQ-Z2](docs/equipe.jpg)

## Chaîne

```
Modèle de Ballé (CompressAI / PyTorch)
   │ export ONNX                      -> 03_export_onnx
   ▼
Aidge  (import, optimisation, quantification)
   ▼
Acetone  (export du réseau en code C)
   ▼
LoCoD  (répartition CPU / FPGA)
   ├─ CPU  : compilation croisée ARM (Docker SDK)   -> 04_docker_sdk
   └─ FPGA : Panda-Bambu (C -> VHDL) puis Vivado (bitstream)
   ▼
Carte PYNQ-Z2 : fpgautil -b fpga.bin puis ./locod-cpu
```

## Contenu du dépôt

| Dossier | Rôle |
|---|---|
| `01_compressai/` | Référence sur PC : `test_cai.py` (une image), `bench_cai.py` (200 images, plusieurs qualités), `bench_models.py` (comparaison de 5 modèles CompressAI à qualité 3), `courbes_modeles.py` (qualité en fonction du débit pour les 5 modèles sur les niveaux 1 à 8, comparaison à débit égal et à qualité égale), `quantif_int8.py` (simulation d'un calcul entier int8 des convolutions : perte de qualité et de débit), `visuel_images.py` (image avant / après compression) |
| `02_convolution_cpu/` | Mesures de vitesse des 4 convolutions de l'encodeur sur la carte : `conv_bench.c` (v1) et `conv_bench2.c` (v2), plus `locod_conv_test/main.c` (programme LoCoD CPU seul) |
| `03_export_onnx/` | Un dossier par modèle CompressAI (factorized, hyperprior, mbt2018-mean, mbt2018, cheng2020) avec `export_onnx.py` et les fichiers `.onnx` (GDN réécrite en opérateurs standard) |
| `04_docker_sdk/` | `Dockerfile` de l'image `sdk_pynqz2` (compilation ARM) |
| `05_benchmark_carte/` | Benchmark complet sur la carte : encodeur + codeur rANS + décodeur en C, 200 images, comparaison avec le PC |
| `06_test_fpga/` | Test du FPGA sur la carte : conversion du bitstream (`bit2bin.py`), rapport lisible (`rapport_fpga.py`), sortie du test |
| `07_test_acetone_ga/` | Test de l'export Acetone de g_a sur PC et sur la carte |
| `08_affinage/` | Affinage sur le dataset (`affiner.py`), entraînement int8 (`affiner_qat.py`), encodage / décodage (`codec.py`) |
| `09_energie/` | Mesure de l'énergie par image avec un wattmètre (`energie.py`, `boucle_energie.sh`) |
| `docs/` | `resultats.md` (chiffres mesurés), `commandes.md` (commandes utiles) |

Les fichiers `.onnx` sont versionnés dans `03_export_onnx/<modèle>/`. On peut les régénérer avec `export_onnx.py`.

## Démarrage rapide

```bash
# 1. Référence PC
python3 -m venv ~/venv-cai && source ~/venv-cai/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
pip install compressai
python 01_compressai/test_cai.py <image.png> 3
python 01_compressai/bench_cai.py 200

# 2. Export ONNX
pip install "numpy<2" onnx onnxscript onnxruntime
cd 03_export_onnx/bmshj2018-factorized && python export_onnx.py 3 64   # ou : bash 03_export_onnx/tout_exporter.sh 3 64

# 3. Test de vitesse sur la carte (voir docs/commandes.md)
```

## Avancement

- [x] Carte branchée, SSH, exécution de programmes ARM
- [x] Chaîne LoCoD CPU seul (compilation croisée ARM)
- [x] Référence PC (taux, PSNR, vitesse)
- [x] Vitesse des convolutions sur la carte (naïf vs NEON)
- [x] Export ONNX encodeur + décodeur (vérifié identique à PyTorch)
- [x] Export ONNX des 5 modèles CompressAI (`03_export_onnx/`)
- [x] Test du FPGA sur la carte avec un exemple LoCoD (`06_test_fpga/`)
- [x] Benchmark 200 images sur la carte (implémentation C de référence, `05_benchmark_carte/`) : voir tableau ci-dessous
- [x] Banc de test prêt à brancher le code Acetone / FPGA (`05_benchmark_carte/build_acetone.sh`, testé sur PC)
- [x] Étude de quantification int8 sur PC (perte de 1,4 dB, débit inchangé, `01_compressai/quantif_int8.py`)
- [x] Banc complet lancé en une commande sur la carte, avec visuel des images reconstruites par la carte (`05_benchmark_carte/visuel_carte.png`)
- [ ] Import dans Aidge
- [ ] Export C avec Acetone (encodeur bmshj2018-factorized généré, pas encore mesuré sur la carte)
- [ ] Intégration dans LoCoD, test CPU sur la carte
- [x] Premier test du FPGA sur l'encodeur factorized (bitstream et programme des camarades) : convolutions conv2/4/6 en int8 sur FPGA, résultat identique au CPU, x1,70 sur ces couches, x1,33 sur l'encodeur
- [ ] FPGA (Vivado 2022.2 + Panda-Bambu) : chaîne complète (décodeur, qualité et taux sur 200 images)
- [ ] Comparaison CPU / CPU + FPGA

## Résultats actuels (200 images 64x64, bmshj2018_factorized q3)

| | PC (PyTorch) | Carte PYNQ-Z2 (C, CPU seul) |
|---|---|---|
| Octets moyens / image | 160.8 | 158.3 |
| PSNR moyen | 30.47 dB | 30.47 dB |
| Taux de compression | 76.4:1 | 77.6:1 |
| Compression | 3.5 ms | 922.7 ms |
| Décompression | 3.7 ms | 861.8 ms |

La carte donne le même résultat que le PC (0 symbole différent, écart PSNR max 0.027 dB) mais ~250x plus lentement : c'est la base de comparaison pour l'accélération FPGA. Détails dans `docs/resultats.md`.

### Exemples avant / après compression

![Original, image reconstruite et carte des erreurs, 3 images](docs/visuel_images.png)

Trois images du jeu de test (modèle `bmshj2018_factorized`, qualité 3), générées par `01_compressai/visuel_images.py`. Colonnes : original (12 288 octets), image après compression et décompression, carte des erreurs (multipliée par 5). Les images douces (nébuleuses) passent à environ 96:1 et 99:1 pour 31,6 dB. Le champ d'étoiles, plein de petits détails, coûte plus d'octets (328, soit 37,5:1) et la qualité tombe à 22,3 dB.

### Images reconstruites par la carte

![Original, image reconstruite par la carte et carte des erreurs, 4 images](docs/visuel_carte.png)

Quatre images du lot de 200, choisies de la mieux à la moins bien reconstruite (`05_benchmark_carte/visuel_carte.py`), compressées et décompressées **sur la PYNQ-Z2** (CPU seul, code C de référence). La qualité dépend du contenu : 40,5 dB et 175:1 pour une image presque noire, 17,9 dB et 28,6:1 pour un champ d'étoiles très dense. Le temps de calcul, lui, est le même pour toutes (environ 0,9 s en compression et 0,9 s en décompression).

