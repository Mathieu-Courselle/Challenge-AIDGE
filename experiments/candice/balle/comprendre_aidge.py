import aidge_core
import aidge_backend_cpu
import aidge_onnx
from collections import Counter

# Aidge lit le fichier et construit ses propres opérateurs.
graphe = aidge_onnx.load_onnx("run01/ga.onnx")

# Compter les types d'opérateurs présents.
compteur = Counter(
    noeud.type()
    for noeud in graphe.get_nodes()
)

print("\nOpérateurs présents dans l'encodeur Aidge :")

for type_operateur, nombre in sorted(compteur.items()):
    print(f"{type_operateur} : {nombre}")
