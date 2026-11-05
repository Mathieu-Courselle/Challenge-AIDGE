# Reproduire les expériences

## Dépendances

Python 3.10.22 et GCC sur Linux x86_64 ont été utilisés. Les versions historiques
complètes sont dans `requirements.lock.txt` ; les références `file://` locales
ont été remplacées par les versions relevées dans les métadonnées installées.
Ce fichier est un relevé de versions, pas un verrou universel avec hashes.

Créer son propre venv, puis installer les paquets CPU :

```bash
python3.10 -m venv /chemin/vers/venv-balle
source /chemin/vers/venv-balle/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1+cpu' 'torchvision==0.29.1+cpu'
python -m pip install -r requirements.txt
```

Les scripts Aidge nécessitent aussi les modules listés dans `requirements-aidge.txt`.
L'installation d'origine utilisait des builds locaux Aidge 0.10.1 ; leurs sources
et roues ne sont pas embarquées ici. Installer les distributions compatibles avec
sa plateforme ou reconstruire ces modules à cette version. La disponibilité des
roues sur un poste neuf n'a pas été vérifiée. Ne pas copier les anciens chemins
locaux. La quantification a historiquement signalé une dépendance CUDA manquante :
les tests CPU passent dans l'environnement disponible, sans prouver que toutes
les dépendances déclarées sont satisfaites. Ne pas installer CUDA pour ce motif
sans examiner son environnement. Les essais de préparation n'ont installé ni
mis à jour aucun paquet de l'environnement d'origine.

Les constructeurs `pretrained=True` utilisent le cache CompressAI/PyTorch ou
téléchargent leurs poids. Les checkpoints sauvegardés dans les expériences
conservent les poids réellement utilisés. Les comparaisons Q1/Q3/Q5 peuvent
nécessiter un accès réseau si ces variantes ne sont pas en cache.

## Toujours travailler dans une copie

Les chemins des scripts sont relatifs au **répertoire courant**. Depuis la racine
du dépôt, après activation du venv :

```bash
balle_replay=$(mktemp -d)
cp -a experiments/candice/balle "$balle_replay/experience"
cd "$balle_replay/experience"
python run_balle.py --out nouvelle_reference --runs 10
python prepare_partition.py nouvelle_reference
python benchmark_float32.py
python profiler_decodeur.py
```

Les sorties restent dans cette copie, dont le chemin est dans `$balle_replay`.
`run01/ga.onnx` reçoit `[1,3,64,64]` ; `run01/gs.onnx` reçoit un latent
`[1,192,4,4]`. `benchmark_float32.py` et `profiler_decodeur.py` profilent `gs` ;
`profiler_balle.py` profile `ga`. Les profils incluent l'échauffement et les
mesures : 110 exécutions par nœud, contre 100 latences chronométrées.
La latence avec profilage actif et optimisations désactivées n'est pas une
mesure de performance optimale en production.

Les scripts qui utilisent `mkdir(exist_ok=False)` refusent une sortie déjà
présente. Pour les rejouer, renommer le résultat correspondant **dans la copie**
avant lancement, par exemple `mv photo_demo_01 photo_demo_01_historique`, puis
`python photo_demo.py`. Certains scripts écrasent leurs propres fichiers de sortie
(quantification, profilage, reconstruction photo) ; leur exécution doit rester
dans cette copie. Ne pas lancer toute la série dans le dossier historique.

## Expériences et entrées

| Script ou groupe | Entrées | Sorties historiques |
|---|---|---|
| `run_balle.py` | poids factorized Q3, image optionnelle ou bruit déterministe | `run01/`, `mon_test/` ; choisir un nouveau `--out` |
| `prepare_partition.py` | checkpoint et entrée `ga` du dossier passé en argument | `partition_conv0/` dans ce dossier |
| `photo_demo.py`, `batch_photos.py` | `run01/checkpoint.pt`, photo PNG ou `batch_inputs.zip` | `photo_demo_01/`, `batch_photos_01/` |
| `essai_photo_aidge.py` | photo, `run01/ga.onnx`, `run01/gs.onnx` | `reconstruction_aidge.png` |
| `comprendre_aidge.py`, `verifier_quantification.py` | `run01/ga.onnx` | diagnostic stdout |
| `isoler_conv.py`, `quantifier_conv.py` | `run01/ga.onnx`, `conv0_float.onnx`, archive calibration, `images_validation/` | convolution isolée, sorties NPY et validation INT8 JSON |
| `tester_factorized_q5.py` | poids Q5 et `run01/ga_input.npy` | `factorized_q5_ga_01/` |
| `tester_hyperprior.py`, `tester_hyperprior_aux.py` | poids hyperprior Q3 puis checkpoint local et références | `hyperprior_ga_01/`, `hyperprior_aux_01/` |
| `inspecter_hs.py` | `hyperprior_aux_01/hs.onnx` | diagnostic stdout |
| `preparer_convtranspose.py`, `preparer_convtranspose2.py` | `hyperprior_aux_01/hs.onnx`, entrée `hs` | `test_convtranspose_01/`, `test_convtranspose_02/` |
| `preparer_hs_c.py` | modèle `hs`, références, source C du premier test | poids et `kernel.h` dans `hs_c_manuel_01/` |
| `comparer_modeles.py` | 45 images de validation, factorized/hyperprior Q1/Q3/Q5 | `comparaison_modeles_01/` (CSV et reconstructions) |

`essai_photo_aidge.py` transmet le latent brut à `gs`, sans codage entropique :
ce diagnostic d'inférence n'est pas une validation de la compression complète.
La référence complète avec codage/décodage est `run_balle.py`.
Les payloads de démonstration ne sont pas des conteneurs autonomes : conserver
le modèle, la qualité et les dimensions indiqués dans les métadonnées associées.

## Sources C conservées

Dans chaque dossier `export_*` : `make -j2` construit `bin/run_export`,
`make benchmark` construit `bin/benchmark`. Exécuter les programmes depuis leur
dossier. Les poids en en-têtes C sont volumineux mais nécessaires à ces builds ;
le script de génération exact de ces trois exports n'était pas présent à la
racine du dossier source. Les retirer empêcherait de rejouer ces exports tels quels.
La commande de benchmark conserve les options historiques `-O0` ; ces mesures
ne prouvent pas les performances d'un binaire optimisé.

Dans chacun des deux dossiers `test_convtranspose_*` :

```bash
gcc -O2 -Wall -Wextra test_convtranspose.c -o test_convtranspose
./test_convtranspose
```

Dans `hs_c_manuel_01` : `gcc -O2 -Wall -Wextra hs.c -o hs && ./hs`.
Comparer `sortie_c.f32le` à `reference.npy` avec `numpy.testing.assert_allclose`,
`atol=rtol=1e-4`, en conservant les formes et le format float32 little endian.

Les répertoires historiques incluent ces sources C. Les scripts de préparation
régénèrent les données ; ils ne recréent pas tous les programmes C écrits à la
main. Conserver ces sources lors d'un rejeu.
