# Expériences de Lucas : export Aidge optimisé et portage LoCod sur PYNQ-Z2

Compression des images transmises par un rover lunaire avec le **codeur de J. Ballé**
(`bmshj2018-factorized`, CompressAI), optimisé avec **Aidge**, exporté en C avec
**Aidge Export Acetone**, puis réparti entre le CPU (ARM Cortex-A9) et le FPGA
d'une carte **PYNQ-Z2** (Zynq-7020) avec **LoCod**.

Travail de Lucas Minaberry : export Aidge / Acetone optimisé et portage LoCod (CPU + FPGA) du codeur.

## Organisation du dossier

| Dossier | Contenu |
|---|---|
| `export_aidge/` | Export ONNX des modèles CompressAI, optimisation dans Aidge et export Acetone du codeur |
| `export_aidge/bmshj2018-factorized-q8/` | Qualité 8 : affinage, élagage à 128 canaux, décodeur au sol |
| `locod_sandbox/` | Portage LoCod (CPU + FPGA), scripts de simulation, de synthèse et d'installation |
| `locod_sandbox/aidge_locod_q8n128/` | Version livrée (qualité 8, 128 canaux) |
| `locod_sandbox/pynqz2_port/` | Support de la carte PYNQ-Z2 ajouté à LoCod |
| `contributions_aidge/` | Correctif proposé à Aidge Export Acetone (calcul de la mémoire) et scripts de reproduction |
| `docs/` | Cours, guides et rapports du projet (HTML et PDF) |
| `CAO_Hexapod/` | Pièces mécaniques (SolidWorks et STL) |

Chaque sous-dossier important a son propre `README.md`.

## Installation

L'environnement est décrit dans [`locod_sandbox/INSTALLATION_WSL.md`](locod_sandbox/INSTALLATION_WSL.md)
(WSL2, Docker, Bambu, Vivado, SDK PetaLinux de la carte).

Environnement Python :

```bash
python3 -m venv venv
. venv/bin/activate
pip install -r requirements.txt
```

LoCod se récupère à part : <https://github.com/viveris/LoCod>.

### Variables d'environnement

Les scripts trouvent leurs fichiers grâce à deux variables :

| Variable | Rôle | Valeur par défaut |
|---|---|---|
| `AIDGE_PROJECT` | ce dossier (`experiments/lucas`) | `/mnt/d/aidge_project` |
| `AIDGE_DATASET` | dossier des images (`train/` et `test/`, PNG 64×64) | `~/aidge_project/DataSet` |

```bash
export AIDGE_PROJECT=/chemin/vers/aidge_project
export AIDGE_DATASET=/chemin/vers/DataSet
```

## Fichiers non inclus

Ils sont exclus (voir `.gitignore`) parce qu'ils sont trop gros, recréés par les scripts ou
appartiennent à d'autres :

- **Modèles ONNX** : recréés par les scripts `export_onnx.py` et `export_balle*.py` des dossiers de `export_aidge/`.
- **Poids entraînés** (`*.pth.tar`) : à publier dans une *Release* GitHub.
- **Code C généré** (`export_ga_*/`, `ga_locod.c`, `balle_locod.c`) : recréé par `optim_export_acetone*.py`
  et `gen_*_locod.py`.
- **Résultats de compilation** (`locod_sandbox/build/` : bitstreams, rapports Vivado).
- **Jeu d'images** du challenge.
- **Articles scientifiques** cités :
  - J. Ballé et al., *End-to-end Optimized Image Compression*, ICLR 2017
  - J. Ballé et al., *Variational Image Compression with a Scale Hyperprior*, ICLR 2018 (arXiv 1802.01436)
  - D. Minnen et al., *Joint Autoregressive and Hierarchical Priors for Learned Image Compression*, NeurIPS 2018 (arXiv 1809.02736)
  - Z. Cheng et al., *Learned Image Compression with Discretized Gaussian Mixture Likelihoods and Attention Modules*, CVPR 2020 (arXiv 2001.01568)
  - J. Bégaint et al., *CompressAI: a PyTorch library and evaluation platform for end-to-end compression research*, 2020 (arXiv 2011.03029)
  - Coggiola et al., article LoCod, SPIE 2024
  - Moineau et al., article Aidge, ERTS 2026

## Outils utilisés

- Aidge : <https://gitlab.eclipse.org/eclipse/aidge/aidge>
- Aidge Export Acetone : <https://gitlab.eclipse.org/eclipse/aidge/aidge_export_acetone>
- LoCod : <https://github.com/viveris/LoCod>
- CompressAI : <https://github.com/InterDigitalInc/CompressAI>
