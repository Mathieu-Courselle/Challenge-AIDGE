# Environnement de travail DEEPGREEN — où est quoi (mis à jour le 03/12/2026)

## 1. Sur ton PC (la seule copie durable avec GitHub)
```
C:\Users\hugop\
├── Downloads\                    livraisons de Claude : v42.zip, v44, v45, v46, v47 … (toujours un NOUVEAU dossier vNN)
│   └── aidge_locod_q8n128\       copie du dossier de livraison des camarades (depuis D:, que WSL ne lit pas)
├── balle_carte\                  dossier d'échange Windows <-> carte (scp.exe) ; vidé et rempli par les scripts
D:\aidge_project\locod_sandbox\build\aidge_locod_q8n128\   livraison des camarades (source, non lisible depuis WSL)

Debian (WSL) :
~/Challenge-AIDGE/                dépôt git (origin = github.com/Mathieu-Courselle/Challenge-AIDGE, branche main)
├── 03_export_onnx/               exports ONNX (q3, q8)
├── 05_benchmark_carte/           TOUS les scripts de mesure
│   ├── balle.c, metriques.h, lancer_banc.sh, mesure_q8_complete.sh      secours : modèle balle.c CPU seul
│   ├── mesure_locod_complete.sh, metriques_locod.py, diag_locod.py      chaîne de l'équipe (locod-cpu + FPGA)
│   ├── rans_enc.c, export_tables.py, test_rans.py, lit_pth.py           codage rANS sur carte (nouveau)
│   ├── installer_livraison_equipe.sh                                    range une livraison des camarades
│   ├── prep_locod4.py, lancer_flux.sh, board_run_flux.sh                images + flux sur carte
│   └── locod_data/, board_data/  fichiers temporaires de mesure (hors git : *.bin)
├── modeles/
│   ├── q8/                       balle.c q8 : weights.bin, int8.bin, résultats (EXPÉRIMENTATION, hors chaîne officielle)
│   ├── equipe_q8n128/            NOUVEAU : livraison de l'équipe
│   │   ├── README_equipe.md, canaux_latents.json, quantif_resultats.json   (suivis par git)
│   │   ├── binaires/             fpga_8.bin, locod-cpu_13                    (hors git)
│   │   ├── sol/                  modele_q8.py, evaluer_latents_q8.py, modele_q8n128.pth.tar, decodeur_sol_q8n128.pth.tar
│   │   └── resultats/            une archive par mesure : <locod>_<fpga>/ (suivie par git)
│   └── chaine_equipe_complet/    anciennes mesures (chaîne q8 non élaguée, locod-cpu 12 + fpga 7)
~/DataSet/{train,test}/           dataset (test = 1 248 images) ; ~/venv-cai = environnement Python (torch, compressai)
Carte PYNQ-Z2 : root@192.168.0.10, dossier /home/root (les scripts y déposent binaires, images, latents_flux.bin, octets_flux.bin)
```

## 2. Côté Claude (ce que je garde, et sa durée de vie)
- **Conteneur cloud temporaire** : `/tmp/claude-0/-home-claude/2a8c4df2-cb28-5942-acbd-ff7c69ec5f2a/scratchpad/`
  `q8/v41`, `q8/v42` (anciennes versions de 05_benchmark_carte), `r/` (rANS + scripts du 03/12), `w/` (zips). Copies de travail dans `/tmp/s/`.
  Livrables dans `/mnt/user-data/outputs/vNN`, envoyés vers `Downloads\vNN`. **Tout cela disparaît avec la session** : ce qui compte est ce que tu as copié dans ton dépôt.
- **Pas d'accès à GitHub, ni à PyTorch, ni à ta carte** depuis mon conteneur : je prépare et je teste ce qui est testable (C, numpy, shell), tu lances sur ta machine.
- **Durable côté Claude** : les documents du Project DEEPGREEN (`claude/regles_officielles_mesure.md`, `claude/mesure_dataset_complet.md`, `claude/resultats_q8_balle_c.md`, ce fichier) et la mémoire du projet.

## 3. Commandes de reprise (rappel)
```
cd ~/Challenge-AIDGE/05_benchmark_carte && source ~/venv-cai/bin/activate
bash mesure_q8_complete.sh                  # balle.c (secours), 1 248 images, ~25-30 min
bash mesure_locod_complete.sh [N]           # chaîne de l'équipe (dernière livraison installée), N images ou tout le dataset
```
