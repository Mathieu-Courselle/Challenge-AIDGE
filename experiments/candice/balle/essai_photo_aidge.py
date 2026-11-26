import numpy as np
from PIL import Image

import aidge_core as ai
import aidge_backend_cpu
import aidge_onnx


# Cette fonction exécute un réseau avec Aidge.
def executer_aidge(chemin, entree):
    graphe = aidge_onnx.load_onnx(chemin)

    graphe.compile(
        backend="cpu",
        datatype=ai.dtype.float32,
        dims=[list(entree.shape)],
    )

    tenseur = ai.Tensor(np.ascontiguousarray(entree))
    tenseur.set_backend("cpu")
    tenseur.set_datatype(ai.dtype.float32)

    ordonnanceur = ai.SequentialScheduler(graphe)
    ordonnanceur.forward(data=[tenseur])

    sorties = graphe.get_ordered_outputs()
    assert len(sorties) == 1

    noeud, indice = sorties[0]
    return np.array(noeud.get_operator().get_output(indice))


# 1. Charger la photo.
image = Image.open("photo_0300724_000.png").convert("RGB")
assert image.size == (64, 64), "Il faut une image de 64 x 64 pixels."

# 2. Préparer les pixels pour Aidge.
x = np.asarray(image, dtype=np.float32) / 255.0
x = x.transpose(2, 0, 1)[None, ...].copy()

# 3. Exécuter l'encodeur.
print("Exécution de l'encodeur Aidge...")
y = executer_aidge("run01/ga.onnx", x)
print("Forme de la représentation :", y.shape)

# 4. Exécuter le décodeur.
print("Exécution du décodeur Aidge...")
x_reconstruite = executer_aidge("run01/gs.onnx", y)

# 5. Transformer la sortie en image.
pixels = x_reconstruite[0].transpose(1, 2, 0)
pixels = (np.clip(pixels, 0, 1) * 255).round().astype(np.uint8)

# 6. Enregistrer l'image obtenue.
Image.fromarray(pixels).save("reconstruction_aidge.png")

print("Terminé : image enregistrée dans reconstruction_aidge.png")