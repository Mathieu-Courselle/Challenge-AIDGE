# Validation locale du 5 novembre 2026

## Résultat

Les 20 scripts ont été exécutés avec succès dans une copie de données séparée.
Les 20 scripts passent aussi l'analyse syntaxique. Les 10 modèles ONNX conservés
passent `onnx.checker` et l'inférence ONNX Runtime comparée à leurs références.
Les 6 programmes C recompilés passent la comparaison numérique à `atol=rtol=1e-4`.
Les trois programmes de benchmark C compilent ; leurs 100 itérations n'ont pas
été relancées. Les erreurs et avertissements détaillés restent dans les logs
locaux de préparation, hors de ce dossier publiable.

L'environnement est un venv neuf sans installation de paquets, qui accède aux
paquets du venv existant en lecture via un fichier `.pth`. Les caches PyTorch et
les données ont été copiés. Ce contrôle valide les scripts dans l'environnement
disponible ; il ne valide pas une installation des dépendances sur un poste neuf.
Aucun résultat original n'a servi de destination aux tests. Les durées de test
ci-dessous ne remplacent pas les mesures historiques.

## Exécutions

| Contrôle | Code de sortie | Durée (s) |
|---|---:|---:|
| `run_balle` | 0 | 6.98 |
| `prepare_partition` | 0 | 1.27 |
| `comprendre_aidge` | 0 | 0.67 |
| `inspecter_hs` | 0 | 0.16 |
| `benchmark_float32` | 0 | 0.57 |
| `profiler_decodeur` | 0 | 0.62 |
| `profiler_balle` | 0 | 0.62 |
| `essai_photo_aidge` | 0 | 0.87 |
| `photo_demo` | 0 | 3.37 |
| `batch_photos` | 0 | 3.52 |
| `isoler_conv` | 0 | 0.67 |
| `verifier_quantification` | 0 | 0.67 |
| `quantifier_conv` | 0 | 1.22 |
| `tester_factorized_q5` | 0 | 4.17 |
| `tester_hyperprior` | 0 | 4.17 |
| `tester_hyperprior_aux` | 0 | 4.22 |
| `comparer_modeles` | 0 | 9.54 |
| `preparer_convtranspose` | 0 | 0.21 |
| `test_convtranspose_01_compile` | 0 | 0.11 |
| `test_convtranspose_01_execute` | 0 | 0.0 |
| `preparer_convtranspose2` | 0 | 0.21 |
| `test_convtranspose_02_compile` | 0 | 0.11 |
| `test_convtranspose_02_execute` | 0 | 0.0 |
| `preparer_hs_c` | 0 | 0.16 |
| `hs_c_manuel_01_compile` | 0 | 0.11 |
| `hs_c_manuel_01_execute` | 0 | 0.36 |
| `export_factorized_q5_ga_01_make` | 0 | 2.72 |
| `export_factorized_q5_ga_01_execute` | 0 | 0.72 |
| `export_factorized_q5_ga_01_benchmark_build` | 0 | 2.77 |
| `export_hyperprior_ga_01_make` | 0 | 2.67 |
| `export_hyperprior_ga_01_execute` | 0 | 0.72 |
| `export_hyperprior_ga_01_benchmark_build` | 0 | 2.82 |
| `export_hyperprior_ha_01_make` | 0 | 1.87 |
| `export_hyperprior_ha_01_execute` | 0 | 0.03 |
| `export_hyperprior_ha_01_benchmark_build` | 0 | 1.87 |

## Comparaisons numériques

| Modèle ou programme | Écart absolu maximal |
|---|---:|
| `run01/ga.onnx` | 3.14712524e-05 |
| `run01/gs.onnx` | 4.76837158e-07 |
| `mon_test/ga.onnx` | 3.14712524e-05 |
| `mon_test/gs.onnx` | 4.76837158e-07 |
| `hyperprior_ga_01/ga.onnx` | 1.43051147e-05 |
| `factorized_q5_ga_01/ga.onnx` | 5.34057617e-05 |
| `hyperprior_aux_01/ha.onnx` | 3.81469727e-06 |
| `hyperprior_aux_01/hs.onnx` | 4.76837158e-06 |
| `test_convtranspose_01/convtranspose.onnx` | 0 |
| `conv0_float.onnx` | 2.38418579e-07 |
| `test_convtranspose_01_C` | 2.86102295e-06 |
| `test_convtranspose_02_C` | 2.0980835e-05 |
| `hs_c_manuel_01_C` | 1.14440918e-05 |
| `export_factorized_q5_ga_01_C` | 4.19616285e-05 |
| `export_hyperprior_ga_01_C` | 2.00272069e-05 |
| `export_hyperprior_ha_01_C` | 5.84128312e-06 |

## Corrections et limites

- `profiler_decodeur.py` : chaîne formatée réparée, texte parasite retiré et
  vérification des dimensions alignée sur le latent `[1,192,4,4]`.
- `batch_photos.py` et `photo_demo.py` : racine absolue remplacée par le répertoire
  courant ; lancer dans la copie de travail documentée.
- `requirements.lock.txt` : versions Aidge vérifiées dans les métadonnées
  installées, sans URL `file://` privée. Dépendances directes et Aidge également
  séparées dans deux fichiers lisibles. Disponibilité sur les index non vérifiée.
- README et diagnostics : chemins personnels et adresse SSH anonymisés. Les
  rapports d'expérience, modèles, checkpoints et références numériques restent
  conservés. Les poids et données numériques copiés n'ont pas été modifiés.
- Trois Makefiles : séparation de `main.c` et `benchmark.c` pour éviter deux
  définitions de `main` ; ajout d'une cible `benchmark`.
- Pas de validation FPGA ni de validation sur PYNQ-Z2 pendant cette préparation.

Le fetch exécuté par l'utilisatrice a récupéré `origin/main` à `6b93975`.
Cette référence et ses objets ont ensuite été transférés au dépôt autonome.
La branche `candice/balle-avancement-20261105` part désormais exactement de
`6b93975b3fa5f65547ebde0db8ea0e60a18f9f33`, avec les ajouts Ballé indexés.
Aucun chevauchement de chemin n'a été trouvé dans cette version du dépôt du groupe.
La base précédente est conservée sur une branche locale de secours.
Aucun fichier existant du projet commun n'est modifié ou supprimé par cette
préparation. Aucune modification du tutoriel MNIST n'est intégrée.

Avertissements observés : dépréciation TorchScript/export ONNX historique et
comparaisons de valeurs non signées avec zéro dans le C généré (`-Wtype-limits`).
Ils n'empêchent ni compilation ni validation numérique. Les kernels générés
ont été conservés sans réécriture.

Tous ces tests ont été relancés après la synchronisation sur `6b93975`,
dans une nouvelle copie isolée. Les résultats historiques restent inchangés.
