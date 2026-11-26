# Expériences Ballé : compression, Aidge et exports C

Les mesures historiques ci-dessous datent du 23 octobre 2026. Les essais
complémentaires (hyperprior, INT8, C, profilage) sont conservés avec leurs rapports.
Voir [REPRODUCTION.md](REPRODUCTION.md) pour rejouer sans écraser ces résultats,
[INVENTAIRE.json](INVENTAIRE.json) pour la sélection exhaustive et
[VALIDATION.md](VALIDATION.md) pour les vérifications du 5 novembre 2026.

## Environnement réellement vérifié

Plateforme historique : Ubuntu x86_64, Python 3.10.22.
Imports réussis : aidge_core, aidge_backend_cpu, aidge_onnx 0.10.1.
API inspectées dans les bindings installés : `load_onnx`,
`GraphView.compile(backend, datatype, device=0, dims=[])`,
`SequentialScheduler.forward(forward_dims=True, data=[])`.

Ajouts : torch 2.14.1+cpu, torchvision 0.29.1+cpu, CompressAI 1.2.8,
ONNX Runtime 1.23.2. ONNX préexistant : 1.23.2.
CompressAI exige NumPy <2 : passage de 2.2.6 à 1.26.4 et de
ml-dtypes 0.6.0 à 0.5.4 pour conserver la compatibilité des dépendances.
`pip check` signale encore la dépendance CUDA manquante d'aidge_quantization
0.10.1 ; ce module n'était pas utilisé par cette référence initiale.
Les essais INT8 ultérieurs l'utilisent : leur validation locale est détaillée dans VALIDATION.md.

Scripts et résultats sur Ubuntu : `.`.
Les anciens scripts et modèles dans `~/aidge/experiments/test_balle` et
`~/Challenge-AIDGE` ont été lus, sans être modifiés.

## Variante précise

`bmshj2018_factorized(quality=3, metric='mse', pretrained=True)` : prior
factorisé de la famille Ballé 2018, N=128, M=192. Ce choix n'est pas le modèle
à hyperprior. Il permet de commencer avec ga, entropy_bottleneck, gs, sans
réseaux auxiliaires. Poids : `bmshj2018-factorized-prior-3-5c6f152b.pth.tar`.
Le checkpoint chargé est sauvegardé dans chaque dossier de résultats.

GDN/IGDN sont figées avec les paramètres **après reparamétrage**, puis exprimées
par Conv 1x1, Mul, Sqrt et Div. Une assertion compare cette réécriture à l'original.
Export ONNX classique, opset 13, float32 NCHW, dimensions fixes ; aucun repli
silencieux vers un autre exporteur ou opset.

## Résultats exécutés

Entrée synthétique déterministe `[1,3,64,64]`, latent `[1,192,4,4]`.
Validation ONNX complète, comparaison ONNX Runtime/PyTorch et Aidge/PyTorch
avec `atol=rtol=1e-4` : PASS pour les deux graphes.

| Transformation | Écart max ORT/PyTorch | Écart max Aidge/PyTorch | PyTorch médiane | Aidge médiane |
|---|---:|---:|---:|---:|
| ga | 3.15e-5 | 1.19e-5 | 3.96 ms | 60.81 ms |
| gs | 4.77e-7 | 1.85e-6 | 5.33 ms | 114.97 ms |

Trois échauffements, dix répétitions ; PyTorch et ORT configurés à un thread.
Le nombre de threads interne Aidge n'est pas imposé : ces chiffres sont un
point de départ, pas une comparaison de performance à conditions garanties égales.

Référence CompressAI complète : compression médiane 4.86 ms, décompression
6.66 ms ; payload 312 octets, 0.609375 bpp, PSNR 11.05 dB sur bruit aléatoire.
Le bpp estimé par les probabilités vaut 0.60028. Le payload exclut tout en-tête
de conteneur ; le ratio compare au RGB8 brut, jamais à la taille d'un PNG/JPEG.
Ces chiffres ne décrivent pas la performance sur des images naturelles.

Le codage entropique reste dans CompressAI. Le décodeur Aidge est testé avec
un latent quantifié par entropy_bottleneck, pas avec le latent brut de ga.
La chaîne bitstream entièrement Aidge et la stabilité des symboles quantifiés
en remplaçant ga par Aidge ne sont pas encore validées.

## Rejouer sur Ubuntu

```bash
source /chemin/vers/un/venv/bin/activate
# Depuis une copie de travail de ce dossier (voir REPRODUCTION.md).
python run_balle.py --out run02 --runs 50
python run_balle.py --image /chemin/reel/photo.png --out photo01 --runs 50
python prepare_partition.py run02
python -m pip freeze > environnement_rejoue.txt
python -m pip check
```

Chaque sortie doit être un **nouveau dossier**. Une image réelle est chargée en
RGB [0,1], complétée à droite/en bas aux multiples de 64 ; reconstruction recadrée
avant MSE/PSNR. Export ONNX adapté à cette taille fixe. Le script conserve les
entrées, références, sorties Aidge, checkpoint, flux et rapport JSON ; les erreurs
d'une transformation sont consignées et provoquent un code de sortie non nul.

Pour un benchmark exploitable : plusieurs images naturelles identifiées,
résolution fixe ou explicitée, qualité 3 constante, médiane/p95 des latences,
bpp payload et conteneur séparés, PSNR et éventuellement MS-SSIM, CPU et threads
documentés. Séparer temps de chargement/compilation, ga, codage entropique, gs,
puis temps total. Aucun apprentissage ni PTQ avant cette référence.

## Préparation LoCod

`prepare_partition.py` extrait la première convolution depuis le checkpoint
et l'entrée de la référence. Il produit NPY et float32 little endian ainsi qu'un
manifest : NCHW, poids OIHW `[128,3,5,5]`, stride 2, padding 2, dilation 1,
groupes 1, sortie `[1,128,32,32]` pour le test initial.

À cette taille : entrée 49 152 octets, poids 38 400, biais 512, sortie 524 288.
La sortie volumineuse impose de mesurer les transferts. Commencer par comparer
le noyau C CPU aux fixtures (`atol=rtol=1e-4`), puis remplacer ce seul appel par
LoCod CPU. Ensuite seulement synthétiser et mesurer FPGA, transferts et temps
total. Garder GDN, entropie et gs sur CPU au premier essai. Tester aussi une
partition conv+GDN pour limiter les frontières si les outils le permettent.

Les fichiers C locaux `locod_preparation` sont une ébauche antérieure ; leur
correspondance aux poids et leur intégration matérielle ne sont pas présumées.
L'export Acetone et le support FPGA ne sont pas établis par un succès Aidge CPU.

Sources primaires consultées :
- https://github.com/InterDigitalInc/CompressAI/blob/master/compressai/zoo/image.py
- https://interdigitalinc.github.io/CompressAI/_modules/compressai/layers/gdn.html
- https://interdigitalinc.github.io/CompressAI/_modules/compressai/models/google.html
- https://eclipse.dev/aidge/source/API/Onnx/index.html

