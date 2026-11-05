import onnx
from onnx import helper, numpy_helper

modele = onnx.load("hyperprior_aux_01/hs.onnx")

parametres = {
    p.name: numpy_helper.to_array(p)
    for p in modele.graph.initializer
}

for noeud in modele.graph.node:
    if noeud.op_type != "ConvTranspose":
        continue

    print("\nConvolution transposée :", noeud.name)

    for attribut in noeud.attribute:
        print(
            attribut.name,
            "=",
            helper.get_attribute_value(attribut),
        )

    for nom in noeud.input:
        if nom in parametres:
            print("Paramètre :", nom, parametres[nom].shape)
