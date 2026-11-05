from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

dossier = Path("test_convtranspose_02")
dossier.mkdir(exist_ok=False)

modele = onnx.load("hyperprior_aux_01/hs.onnx")

convolutions = [
    n for n in modele.graph.node
    if n.op_type == "ConvTranspose"
]
assert len(convolutions) == 2

deuxieme = convolutions[1]

parametres = {
    p.name: numpy_helper.to_array(p)
    for p in modele.graph.initializer
}

# Récupérer l'entrée de la deuxième convolution et sa sortie
# dans le graphe complet : la première ReLU est donc incluse.
modele = onnx.shape_inference.infer_shapes(modele)

infos = {
    info.name: info
    for info in (
        list(modele.graph.input)
        + list(modele.graph.value_info)
        + list(modele.graph.output)
    )
}

noms = [deuxieme.input[0], deuxieme.output[0]]
sorties_existantes = {s.name for s in modele.graph.output}

for nom in noms:
    if nom not in sorties_existantes:
        modele.graph.output.append(infos[nom])

onnx.checker.check_model(modele)

session = ort.InferenceSession(
    modele.SerializeToString(),
    providers=["CPUExecutionProvider"],
)

x = np.load(
    "hyperprior_aux_01/hs_input.npy",
    allow_pickle=False,
)

entree, reference = session.run(
    noms,
    {session.get_inputs()[0].name: x},
)

poids = parametres[deuxieme.input[1]]
biais = parametres[deuxieme.input[2]]

for nom, tableau in (
    ("input", entree),
    ("weight", poids),
    ("bias", biais),
    ("reference", reference),
):
    np.save(dossier / f"{nom}.npy", tableau)
    tableau.astype("<f4").tofile(dossier / f"{nom}.f32le")

print("Entrée :", entree.shape)
print("Sortie attendue :", reference.shape)
print("Données enregistrées dans :", dossier)
