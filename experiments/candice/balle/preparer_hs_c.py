from pathlib import Path
import shutil

import onnx
from onnx import numpy_helper

dossier = Path("hs_c_manuel_01")
dossier.mkdir(exist_ok=False)

# Réutiliser les fonctions C déjà testées,
# sans conserver le main du test isolé.
source = Path(
    "test_convtranspose_01/test_convtranspose.c"
).read_text()

marqueur = "int main(void)"
assert source.count(marqueur) == 1

fonctions = source.split(marqueur)[0]

assert "static void convtranspose(" in fonctions
assert "static void lire(" in fonctions

(dossier / "kernel.h").write_text(fonctions)

modele = onnx.load("hyperprior_aux_01/hs.onnx")

parametres = {
    p.name: numpy_helper.to_array(p)
    for p in modele.graph.initializer
}

couches = [
    n for n in modele.graph.node
    if n.op_type in ("ConvTranspose", "Conv")
]

assert [n.op_type for n in couches] == [
    "ConvTranspose", "ConvTranspose", "Conv"
]

formes_poids = [
    (128, 128, 5, 5),
    (128, 128, 5, 5),
    (192, 128, 3, 3),
]

for i, couche in enumerate(couches):
    poids = parametres[couche.input[1]]
    biais = parametres[couche.input[2]]

    assert poids.shape == formes_poids[i]
    assert biais.shape == ((128,) if i < 2 else (192,))

    poids.astype("<f4").tofile(dossier / f"w{i}.f32le")
    biais.astype("<f4").tofile(dossier / f"b{i}.f32le")

    print("Couche", i, ": poids", poids.shape)

shutil.copyfile(
    "hyperprior_aux_01/hs_input.npy",
    dossier / "input.npy",
)

shutil.copyfile(
    "hyperprior_aux_01/hs_reference.npy",
    dossier / "reference.npy",
)

import numpy as np

x = np.load(dossier / "input.npy", allow_pickle=False)
assert x.shape == (1, 128, 1, 1)
x.astype("<f4").tofile(dossier / "input.f32le")

print("Préparation terminée :", dossier)
