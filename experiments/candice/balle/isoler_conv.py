from pathlib import Path

import onnx
from onnx.utils import extract_model

import aidge_core
import aidge_backend_cpu
import aidge_onnx
import aidge_quantization as aq


source = Path("run01/ga.onnx")
destination = Path("conv0_float.onnx")

# Éviter d'écraser un fichier existant.
if destination.exists():
    raise FileExistsError(
        "conv0_float.onnx existe déjà. Ne le remplace pas pour l'instant."
    )

modele = onnx.load(str(source))

# Identifier l'entrée image et la première convolution.
parametres = {p.name for p in modele.graph.initializer}
entrees = [
    e.name for e in modele.graph.input
    if e.name not in parametres
]
assert len(entrees) == 1, "Une seule entrée image est attendue."

convolution = next(
    n for n in modele.graph.node
    if n.op_type == "Conv"
)

# Vérifier que cette convolution reçoit directement l'image.
assert convolution.input[0] == entrees[0]

# Extraire la convolution avec ses poids et son biais.
extract_model(
    str(source),
    str(destination),
    input_names=[entrees[0]],
    output_names=[convolution.output[0]],
)

extrait = onnx.load(str(destination))
onnx.checker.check_model(extrait)

print("Fichier créé :", destination)
print("Opérateurs :", [n.op_type for n in extrait.graph.node])

# Vérifier sa compatibilité avec la quantification Aidge.
graphe = aidge_onnx.load_onnx(str(destination))
aq.quantizability_report(graphe)
