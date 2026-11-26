from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnx.utils import extract_model
import onnxruntime as ort

dossier = Path("test_convtranspose_01")
dossier.mkdir(exist_ok=False)

source = Path("hyperprior_aux_01/hs.onnx")
modele = onnx.load(str(source))

# Identifier la première convolution transposée.
noeud = next(
    n for n in modele.graph.node
    if n.op_type == "ConvTranspose"
)

parametres = {
    p.name: numpy_helper.to_array(p)
    for p in modele.graph.initializer
}

entrees = [
    e.name for e in modele.graph.input
    if e.name not in parametres
]

assert len(entrees) == 1
assert noeud.input[0] == entrees[0]

# Extraire cette seule opération avec ses poids et biais.
chemin = dossier / "convtranspose.onnx"

extract_model(
    str(source),
    str(chemin),
    input_names=[entrees[0]],
    output_names=[noeud.output[0]],
)

# Reprendre la vraie entrée déjà préparée pour h_s.
x = np.load(
    "hyperprior_aux_01/hs_input.npy",
    allow_pickle=False,
)

session = ort.InferenceSession(
    str(chemin),
    providers=["CPUExecutionProvider"],
)

reference = session.run(
    None,
    {session.get_inputs()[0].name: x},
)[0]

poids = parametres[noeud.input[1]]
biais = parametres[noeud.input[2]]

# Sauvegarder les tableaux pour la vérification Python
# et les données binaires pour le futur programme C.
for nom, tableau in (
    ("input", x),
    ("weight", poids),
    ("bias", biais),
    ("reference", reference),
):
    assert np.isfinite(tableau).all()

    np.save(dossier / f"{nom}.npy", tableau)

    tableau.astype("<f4").tofile(
        dossier / f"{nom}.f32le"
    )

print("Entrée :", x.shape)
print("Poids :", poids.shape)
print("Biais :", biais.shape)
print("Sortie attendue :", reference.shape)
print("Fichiers enregistrés dans :", dossier)
