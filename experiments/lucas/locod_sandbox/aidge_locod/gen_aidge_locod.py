"""
Construit aidge_locod.c, le fichier UNIQUE donne a locod.sh :
    aidge_core.c  +  les 14 fichiers de poids de l'export Aidge (dnn/include/parameters/*.h), recopies tels quels.
Seule retouche des poids : l'attribut __attribute__((section(".nn_data"))) est retire (inutile hors microcontroleur).

Usage : python3 gen_aidge_locod.py [dossier_export_aidge]
        (defaut : $AIDGE_PROJECT/export_aidge/bmshj2018-factorized/export_ga_test)
"""
import os
RACINE = os.environ.get("AIDGE_PROJECT", "/mnt/d/aidge_project")
DATASET = os.environ.get("AIDGE_DATASET", os.path.expanduser("~/aidge_project/DataSet"))
import sys, os, glob, re

EXPORT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RACINE, "export_aidge/bmshj2018-factorized/export_ga_test")
ICI = os.path.dirname(os.path.abspath(__file__))

poids = []
for f in sorted(glob.glob(os.path.join(EXPORT, "dnn/include/parameters/*.h"))):
    txt = open(f).read()
    txt = re.sub(r'__attribute__\(\(section\("[^"]*"\)\)\)', "", txt)
    txt = txt.replace("#include <stdint.h>", "")
    poids.append(f"/* ---- {os.path.basename(f)} (export Aidge) ---- */\n{txt}\n")
if len(poids) != 14:
    sys.exit(f"14 fichiers de poids attendus dans {EXPORT}/dnn/include/parameters, {len(poids)} trouves")

core = open(os.path.join(ICI, "aidge_core.c")).read()
out = os.path.join(ICI, "aidge_locod.c")
open(out, "w").write(core.replace("/*@@POIDS_AIDGE@@*/", "#include <stdint.h>\n" + "".join(poids)))
print(f"{out} ecrit ({os.path.getsize(out) / 1e6:.1f} Mo, {len(poids)} fichiers de poids)")
