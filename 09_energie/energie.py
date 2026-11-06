"""Energie par image de la carte, a partir de lectures de puissance (wattmetre) et des temps mesures.

Principe : energie (mJ) = puissance (W) x temps (ms). On donne la puissance lue sur le wattmetre pendant que la
configuration tourne en boucle, et le temps par image mesure par le programme (lignes A. B. C. D. de locod-cpu).
On calcule aussi l'energie "en plus du repos" : (P - P_repos) x temps, qui isole le cout du calcul.

Usage :
  python3 energie.py --repos 2.30 --A 3.05 --B 3.40 --C 3.10 --D 3.55
  python3 energie.py --repos 2.30 --A 3.05 --B 3.40 --C 3.10 --D 3.55 --temps A=374.2 B=137.3 C=356.2 D=139.6
Les puissances sont en watts (valeur stable lue sur le wattmetre). Les temps par defaut sont ceux de locod-cpu 4
(serie du 6 novembre 2026). Sortie : tableau Markdown + energie.csv"""
import argparse, csv

NOMS = {"A": "A. flottant, tout CPU", "B": "B. int8, CPU seul", "C": "C. int8, FPGA seul", "D": "D. int8, FPGA + CPU"}
TEMPS = {"A": 374.2, "B": 137.3, "C": 356.2, "D": 139.6}

p = argparse.ArgumentParser()
p.add_argument("--repos", type=float, required=True, help="puissance de la carte au repos (W), FPGA charge, rien ne tourne")
for k in NOMS:
    p.add_argument("--" + k, type=float, help="puissance (W) pendant la configuration " + k)
p.add_argument("--temps", nargs="*", default=[], help="temps par image en ms, ex. A=374.2 B=137.3")
a = p.parse_args()
t = dict(TEMPS)
for kv in a.temps:
    k, v = kv.split("=")
    t[k.upper()] = float(v)

lignes = []
for k in NOMS:
    P = getattr(a, k)
    if P is None:
        continue
    e = P * t[k]
    e_plus = (P - a.repos) * t[k]
    lignes.append((k, P, t[k], e, e_plus))
if not lignes:
    raise SystemExit("donne au moins une puissance : --A, --B, --C ou --D")
ref = next((l for l in lignes if l[0] == "A"), lignes[0])
print("| Configuration | Puissance (W) | Temps (ms) | Energie (mJ/image) | Energie au-dessus du repos (mJ) | vs %s |" % ref[0])
print("|---|---|---|---|---|---|")
for k, P, ms, e, e_plus in lignes:
    print("| %s | %.2f | %.1f | %.0f | %.0f | x%.2f |" % (NOMS[k], P, ms, e, e_plus, ref[3] / e))
print("\nRepos : %.2f W. Rappel : mJ = W x ms. Une config plus rapide a puissance egale consomme moins." % a.repos)
with open("energie.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["config", "puissance_W", "temps_ms", "energie_mJ", "energie_au_dessus_repos_mJ"])
    for k, P, ms, e, e_plus in lignes:
        w.writerow([k, "%.3f" % P, "%.1f" % ms, "%.1f" % e, "%.1f" % e_plus])
print("Ecrit : energie.csv")
