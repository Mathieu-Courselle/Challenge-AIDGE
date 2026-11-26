from pathlib import Path
from collections import Counter

import numpy as np
import torch
import onnx
import onnxruntime as ort

import aidge_core as ai
import aidge_backend_cpu
import aidge_onnx

from compressai.zoo import bmshj2018_hyperprior

# Réutiliser la décomposition des GDN déjà écrite.
from run_balle import freeze


@torch.inference_mode()
def main():
    dossier = Path("hyperprior_ga_01")
    dossier.mkdir(exist_ok=False)

    torch.manual_seed(0)
    torch.set_num_threads(1)

    # Charger le modèle hyperprior préentraîné.
    net = bmshj2018_hyperprior(
        quality=3,
        metric="mse",
        pretrained=True,
    ).cpu().eval()

    torch.save(net.state_dict(), dossier / "checkpoint.pt")

    # Même entrée que notre première référence factorisée.
    x = torch.from_numpy(
        np.load("run01/ga_input.npy", allow_pickle=False)
    )

    assert tuple(x.shape) == (1, 3, 64, 64)

    reference = net.g_a(x).numpy()
    encodeur = freeze(net.g_a)

    # Vérifier la décomposition des GDN.
    np.testing.assert_allclose(
        encodeur(x).numpy(),
        reference,
        atol=1e-4,
        rtol=1e-4,
    )

    np.save(dossier / "input.npy", x.numpy())
    np.save(dossier / "reference.npy", reference)

    # Exporter uniquement l'encodeur principal.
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
    ))

    # Vérifier ONNX Runtime.
    session = ort.InferenceSession(
        str(chemin),
        providers=["CPUExecutionProvider"],
    )

    sortie_onnx = session.run(
        None, {"input": x.numpy()}
    )[0]

    np.testing.assert_allclose(
        sortie_onnx, reference, atol=1e-4, rtol=1e-4
    )

    print("ONNX Runtime / PyTorch : VALIDÉ")

    # Importer et exécuter dans Aidge.
    graphe = aidge_onnx.load_onnx(str(chemin))

    print("Opérateurs Aidge :", Counter(
        n.type() for n in graphe.get_nodes()
    ))

    graphe.compile(
        backend="cpu",
        datatype=ai.dtype.float32,
        dims=[list(x.shape)],
    )

    tenseur = ai.Tensor(x.numpy().copy())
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
    np.save(dossier / "sortie_aidge.npy", sortie_aidge)

    print("Forme de sortie :", sortie_aidge.shape)
    print(
        "Écart maximal Aidge / PyTorch :",
        np.max(np.abs(sortie_aidge - reference)),
    )

    np.testing.assert_allclose(
        sortie_aidge, reference, atol=1e-4, rtol=1e-4
    )

    print("Aidge / PyTorch : VALIDÉ")
    print("Résultats enregistrés dans :", dossier)


if __name__ == "__main__":
    main()
