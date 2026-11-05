"""Compare les latents calcules sur la carte (lat_all.bin) a la reference PyTorch (ref_y.bin) et affiche les temps.
Usage : python3 compare_locod.py lat_all.bin ref_y.bin resultats_locod.txt"""
import sys, re
import numpy as np
lat = np.fromfile(sys.argv[1], dtype="<f4").reshape(-1, 3072)
ref = np.fromfile(sys.argv[2], dtype="<f4").reshape(-1, 3072)[: len(lat)]
tps = []
for l in open(sys.argv[3]):
    m = re.search(r"(\d+)m([\d.]+)s", l)
    if m: tps.append(int(m.group(1)) * 60 + float(m.group(2)))
print("| Image | Temps carte (s) | Ecart max | Latents arrondis differents |")
print("|---|---|---|---|")
for k in range(len(lat)):
    d = np.abs(lat[k] - ref[k])
    nd = int((np.round(lat[k]) != np.round(ref[k])).sum())
    print("| %d | %s | %.3f | %d / 3072 (%.2f %%) |" % (k, ("%.1f" % tps[k]) if k < len(tps) else "?", d.max(), nd, 100 * nd / 3072))
if tps:
    print("\nTemps moyen : %.1f s par image (reference CPU de la carte : 0,9 a 1,2 s)" % (sum(tps) / len(tps)))
print("Ecart moyen |lat - ref| : %.4f" % np.abs(lat - ref).mean())
