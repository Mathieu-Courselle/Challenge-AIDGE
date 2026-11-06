# 09 – Energie de la carte

But : comparer l'énergie par image des configurations A (flottant, CPU), B (int8, CPU), C (int8, FPGA) et D (int8, FPGA + CPU).

## Matériel
Un wattmètre USB ou secteur placé entre l'alimentation et la carte (par exemple un testeur USB à afficheur). Sans lui, aucune mesure d'énergie n'est possible : la carte n'a pas de capteur de puissance accessible.

## Protocole
1. Charger le bitstream (`fpgautil -b fpga3.bin`), ne rien lancer, attendre 30 s, noter la puissance au **repos** (W).
2. Lancer `sh boucle_energie.sh 60` sur la carte et lire la puissance stable après 10 s.
3. Lancer `python3 energie.py --repos <W> --A <W> --B <W> --C <W> --D <W>`.

## Limite à connaître
`locod-cpu 4/5` exécute toujours A, B, C et D l'un après l'autre (aucune option pour n'en lancer qu'une, vérifié dans le binaire). Le wattmètre ne voit donc que la **puissance moyenne du cycle**, pas celle de chaque configuration. Deux solutions :
- demander aux camarades une option `--config B` (ou une variable d'environnement) pour boucler sur une seule configuration. C'est la bonne mesure ;
- en attendant, ne publier que l'énergie du cycle complet : P moyenne x (somme des temps A+B+C+D = environ 1,0 s), sans l'attribuer à une configuration.

## Pour le rapport
Énergie (mJ) = puissance (W) x temps (ms). À puissance voisine, la configuration la plus rapide consomme le moins : c'est le critère à discuter, avec les watts mesurés.
