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


@torch.inference_mode()
def tester(nom, reseau, entree, dossier):
    reference = reseau(entree).numpy().copy()

    np.save(dossier / f"{nom}_input.npy", entree.numpy())
    np.save(dossier / f"{nom}_reference.npy", reference)

    chemin = dossier / f"{nom}.onnx"

    torch.onnx.export(
        reseau,
        entree,
        str(chemin),
        opset_version=13,
        dynamo=False,
        input_names=["input"],
        output_names=["output"],
    )

    modele = onnx.load(str(chemin))
    onnx.checker.check_model(modele, full_check=True)

    print(f"\n--- {nom} ---", flush=True)
    print("Entrée :", tuple(entree.shape), flush=True)
    print("Sortie :", reference.shape, flush=True)
    print("ONNX :", Counter(
        n.op_type for n in modele.graph.node
    ), flush=True)

    session = ort.InferenceSession(
        str(chemin),
        providers=["CPUExecutionProvider"],
    )

    sortie_onnx = session.run(
        None, {"input": entree.numpy()}
    )[0]

    np.testing.assert_allclose(
        sortie_onnx, reference, atol=1e-4, rtol=1e-4
    )
    print("ONNX Runtime / PyTorch : VALIDÉ", flush=True)

    graphe = aidge_onnx.load_onnx(str(chemin))

    print("Aidge :", Counter(
        n.type() for n in graphe.get_nodes()
    ), flush=True)

    graphe.compile(
        backend="cpu",
        datatype=ai.dtype.float32,
        dims=[list(entree.shape)],
    )

    tenseur = ai.Tensor(entree.numpy().copy())
    tenseur.set_backend("cpu")
    tenseur.set_datatype(ai.dtype.float32)

    scheduler = ai.SequentialScheduler(graphe)
    scheduler.forward(data=[tenseur])

    sorties = graphe.get_ordered_outputs()
    assert len(sorties) == 1

    noeud, indice = sorties[0]
    sortie = np.array(
        noeud.get_operator().get_output(indice)
    ).copy()

    assert sortie.shape == reference.shape
    assert np.isfinite(sortie).all()

    print(
        "Écart maximal Aidge / PyTorch :",
        np.max(np.abs(sortie - reference)),
        flush=True,
    )

    np.testing.assert_allclose(
        sortie, reference, atol=1e-4, rtol=1e-4
    )

    np.save(dossier / f"{nom}_aidge.npy", sortie)
    print("Aidge / PyTorch : VALIDÉ", flush=True)


@torch.inference_mode()
def main():
    dossier = Path("hyperprior_aux_01")
    dossier.mkdir(exist_ok=False)

    torch.set_num_threads(1)

    # Reprendre exactement les poids du test précédent.
    net = bmshj2018_hyperprior(
        quality=3,
        metric="mse",
        pretrained=False,
    ).cpu().eval()

    poids = torch.load(
        "hyperprior_ga_01/checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    net.load_state_dict(poids)
    net.update(force=True)

    x = torch.from_numpy(
        np.load(
            "hyperprior_ga_01/input.npy",
            allow_pickle=False,
        )
    )

    # Produire des entrées cohérentes avec le modèle complet.
    y = net.g_a(x)
    y_absolu = torch.abs(y)
    z = net.h_a(y_absolu)

    # Passer par le vrai codage/décodage de z pour obtenir z_hat.
    flux_z = net.entropy_bottleneck.compress(z)
    z_hat = net.entropy_bottleneck.decompress(
        flux_z, z.shape[-2:]
    )

    # ha.onnx reçoit déjà abs(y) :
    # l'opération Abs reste extérieure à ce graphe.
    tester("ha", net.h_a, y_absolu, dossier)
    tester("hs", net.h_s, z_hat, dossier)

    print("\nLes deux réseaux auxiliaires sont validés.")
    print("Résultats dans :", dossier)


if __name__ == "__main__":
    main()
