from pathlib import Path
from collections import Counter

import numpy as np
import torch
import onnx
import onnxruntime as ort

import aidge_core as ai
import aidge_backend_cpu
import aidge_onnx

from compressai.zoo import bmshj2018_factorized
from run_balle import freeze


@torch.inference_mode()
def main():
    dossier = Path("factorized_q5_ga_01")
    dossier.mkdir(exist_ok=False)

    torch.set_num_threads(1)

    # Charger les poids préentraînés Q5.
    net = bmshj2018_factorized(
        quality=5,
        metric="mse",
        pretrained=True,
    ).cpu().eval()

    torch.save(net.state_dict(), dossier / "checkpoint.pt")

    # Utiliser exactement l'entrée de notre référence Q3.
    entree = np.load(
        "run01/ga_input.npy",
        allow_pickle=False,
    )

    assert entree.dtype == np.float32
    assert entree.shape == (1, 3, 64, 64)

    x = torch.from_numpy(entree.copy())

    print("Architecture de l'encodeur Q5 :", flush=True)
    print(net.g_a, flush=True)

    reference = net.g_a(x).numpy().copy()
    encodeur = freeze(net.g_a)

    # Vérifier notre réécriture des GDN.
    np.testing.assert_allclose(
        encodeur(x).numpy(),
        reference,
        atol=1e-4,
        rtol=1e-4,
    )

    np.save(dossier / "input.npy", entree)
    np.save(dossier / "reference.npy", reference)

    chemin = dossier / "ga.onnx"

    torch.onnx.export(
        encodeur,
        x,
        str(chemin),
        opset_version=13,
        dynamo=False,
        input_names=["input"],
        output_names=["output"],
    )

    modele = onnx.load(str(chemin))
    onnx.checker.check_model(modele, full_check=True)

    print("Opérateurs ONNX :", Counter(
        n.op_type for n in modele.graph.node
    ), flush=True)

    # Contrôler l'export ONNX.
    session = ort.InferenceSession(
        str(chemin),
        providers=["CPUExecutionProvider"],
    )

    sortie_onnx = session.run(
        None, {"input": entree}
    )[0]

    np.testing.assert_allclose(
        sortie_onnx,
        reference,
        atol=1e-4,
        rtol=1e-4,
    )

    print("ONNX Runtime / PyTorch : VALIDÉ", flush=True)

    # Importer et exécuter avec Aidge.
    graphe = aidge_onnx.load_onnx(str(chemin))

    print("Opérateurs Aidge :", Counter(
        n.type() for n in graphe.get_nodes()
    ), flush=True)

    graphe.compile(
        backend="cpu",
        datatype=ai.dtype.float32,
        dims=[list(entree.shape)],
    )

    tenseur = ai.Tensor(entree.copy())
    tenseur.set_backend("cpu")
    tenseur.set_datatype(ai.dtype.float32)

    scheduler = ai.SequentialScheduler(graphe)
    scheduler.forward(data=[tenseur])

    sorties = graphe.get_ordered_outputs()
    assert len(sorties) == 1

    noeud, indice = sorties[0]
    sortie_aidge = np.array(
        noeud.get_operator().get_output(indice)
    ).copy()

    assert sortie_aidge.shape == reference.shape
    assert np.isfinite(sortie_aidge).all()

    print("Forme d'entrée :", entree.shape, flush=True)
    print("Forme de sortie :", sortie_aidge.shape, flush=True)
    print(
        "Écart maximal Aidge / PyTorch :",
        np.max(np.abs(sortie_aidge - reference)),
        flush=True,
    )

    np.testing.assert_allclose(
        sortie_aidge,
        reference,
        atol=1e-4,
        rtol=1e-4,
    )

    np.save(dossier / "sortie_aidge.npy", sortie_aidge)

    print("Aidge / PyTorch : VALIDÉ", flush=True)
    print("Résultats dans :", dossier, flush=True)


if __name__ == "__main__":
    main()
