# Test du FPGA sur la PYNQ-Z2

Premier test réussi du FPGA sur la carte, avec un exemple LoCoD (`exemple_pipeline`) fourni par un camarade :
un accélérateur `matvec` (produit matrice vecteur) suivi d'un accélérateur `relu_quant` (ReLU et quantification).
Les fichiers de cet exemple (`fpga.bit`, `fpga.bin`, `locod-cpu`) ne sont pas dans le dépôt.

Résultat : `Verification FPGA == CPU : OK` (voir `sortie_locod_cpu.txt`).
Temps mesurés par le FPGA : matvec 217,2 µs, relu_quant 16,0 µs.

## Fichiers

| Fichier | Rôle |
|---|---|
| `bit2bin.py` | Convertit un `.bit` Vivado en `.bin` « byte swapped » accepté par `fpgautil` |
| `rapport_fpga.py` | Lit la sortie de `locod-cpu` et affiche un rapport simple |
| `sortie_locod_cpu.txt` | Sortie complète du test |

## Procédure

```bash
# 1. sur le PC : convertir le bitstream
python3 bit2bin.py fpga.bit fpga_swapped.bin

# 2. envoyer sur la carte
scp fpga_swapped.bin locod-cpu root@192.168.0.10:/root/

# 3. sur la carte : charger le FPGA puis lancer le programme
ssh root@192.168.0.10 "fpgautil -b /root/fpga_swapped.bin; cat /sys/class/fpga_manager/fpga0/state"
ssh root@192.168.0.10 "chmod +x /root/locod-cpu; /root/locod-cpu"

# 4. rapport lisible (depuis le PC)
ssh root@192.168.0.10 "/root/locod-cpu" | python3 rapport_fpga.py
```

Après le chargement, l'état de `/sys/class/fpga_manager/fpga0/state` doit rester `operating`.

## Problème rencontré : « could not find a sync word »

Le `fpga.bin` d'origine était refusé par `fpgautil` :

```
fpga_manager fpga0: Invalid bitstream, could not find a sync word. Bitstream must be a byte swapped .bin file
```

Le pilote Linux `fpga_manager` du Zynq-7000 exige un `.bin` dont les octets sont inversés par mots de 32 bits
(le mot de synchronisation `AA 99 55 66` doit apparaître sous la forme `66 55 99 AA`).
`bit2bin.py` retire l'en-tête du `.bit` et fait cette inversion.
La règle vient du pilote Linux, pas de la puce : un autre mécanisme de chargement peut se comporter autrement.
Pour la suite, demander un `.bin` déjà « byte swapped » (`bootgen -process_bitstream bin`, non testé ici) ou le `.bit`.

## Ce que ce test prouve et ne prouve pas

- Prouvé : la chaîne conversion, `fpgautil`, `locod-cpu` fonctionne sur notre carte, et le FPGA calcule le même résultat que le CPU.
- Pas prouvé : que notre modèle de Ballé tourne dans le FPGA. Il faut pour cela Vivado 2022.2 et Panda-Bambu pour générer notre propre bitstream.

## Test sur le modèle factorized (5 novembre 2026)

Avec `fpga.bin` (déjà au format Linux : mot de synchronisation `66 55 99 AA`, donc `bit2bin.py` n'est plus nécessaire) et `locod-cpu`, fournis par les camarades :

```
scp.exe fpga.bin locod-cpu root@192.168.0.10:/home/root/
ssh.exe root@192.168.0.10 "chmod +x /home/root/locod-cpu && fpgautil -b /home/root/fpga.bin && /home/root/locod-cpu"
```

Résultat (`sortie_locod_fpga_factorized.txt`) : encodeur en 1209,4 ms tout CPU, 911,5 ms avec les convolutions conv2/4/6 sur FPGA, résultat identique bit à bit. Analyse dans `docs/resultats.md`. Les deux fichiers (4 Mo et 1,8 Mo) ne sont pas dans ce dépôt.


## Second test : nouveau `locod-cpu` (image lue au lancement) + accélérateur conv0 (5 novembre 2026, midi)

Les camarades ont livré un `.bit` (`locod_pynqz2.bit`, Vivado 2026.1, accélérateur `ga_conv0_tile` pour conv0 seulement), puis `fpga 2.bin` et `locod-cpu 2`.
Le `.bit` se convertit avec `bit2bin.py`. **Piège** : un nom de fichier avec espace casse `fpgautil` (« fpga 2.bin » lu comme deux fichiers) et `fpgautil` renvoie quand même un code de succès : toujours lire le message « loaded through FPGA manager successfully ».

Le nouveau `locod-cpu` lit une image PNG/PPM/float32 64x64 (`./locod2 image.png [latents.bin]`) et écrit les 192x4x4 latents. Test automatisé : `bash lancer_banc.sh 3 locod` (voir `05_benchmark_carte/lancer_locod.sh`).

| | Résultat |
|---|---|
| Chargement du bitstream | 70 ms, réussi |
| Temps par image (3 images) | 133,91 à 133,92 s |
| Écart avec PyTorch (sortie flottante de g_a) | 0,000 ; 0 / 3072 latents différents, sur les 3 images |

Le calcul est exact, mais l'encodeur est environ 110 fois plus lent que le CPU seul (1209 ms) : environ 131 ms par appel de l'accélérateur pour 1024 appels par image (4,17 ms en simulation d'après les camarades), temps constant à 10 ms près, avec 34 s de temps système. À élucider avec les camarades (attente par scrutation ? pause fixe ? copies via `/dev/mem` ?). Résultats bruts dans `05_benchmark_carte/locod_data/`.


## Tests de `locod-cpu 3` à `6` (5 et 6 novembre 2026)

`fpga 3.bin` (quatre accélérateurs conv2/4/6) avec quatre versions de `locod-cpu`. Le CPU int8 passe de 313 à **79,3 ms** ; le FPGA seul reste à 331 ms et la configuration FPGA + CPU (80,9 ms) ne gagne rien sur le CPU seul : un accélérateur prend 4,24 ms par tuile (7,21 ms à quatre) contre 0,62 ms pour un cœur CPU. Tableaux par version et par couche, analyse et limites : `docs/resultats.md`, section « Tests de `locod-cpu` 3 à 6 ». Lancer : `bash lancer_banc.sh 6 locod4` dans `05_benchmark_carte/` (variable `LOCOD_BIN` pour choisir la version).
