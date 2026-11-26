
import onnx
import onnxruntime as ort
import numpy as np
import json
from collections import defaultdict
from pathlib import Path

# Modèle à analyser
MODELE = "run01/ga.onnx"

# Vérifier les dimensions d'entrée
model = onnx.load(MODELE)
entree = model.graph.input[0]

print("Entrée du modèle :", entree.name)
print("Dimensions ONNX :", [
    d.dim_value if d.HasField("dim_value") else d.dim_param
    for d in entree.type.tensor_type.shape.dim
])

# Paramètres de profilage
options = ort.SessionOptions()
options.enable_profiling = True
options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_DISABLE_ALL
)
options.intra_op_num_threads = 1

session = ort.InferenceSession(
    MODELE,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

# Entrée de test 64 x 64, valeurs entre 0 et 1
nom_entree = session.get_inputs()[0].name
forme = session.get_inputs()[0].shape

print("Forme attendue :", forme)

# Vérifier la compatibilité des dimensions
if len(forme) != 4:
    raise ValueError("Entrée non compatible avec NCHW.")

for attendu, obtenu in zip(forme, [1, 3, 64, 64]):
    if isinstance(attendu, int) and attendu != obtenu:
        raise ValueError(
            f"Dimension incompatible : {forme}"
        )

x = np.random.default_rng(42).random(
    (1, 3, 64, 64), dtype=np.float32
)

# Échauffement
for _ in range(10):
    session.run(None, {nom_entree: x})

# Mesures
for _ in range(100):
    session.run(None, {nom_entree: x})

fichier_profil = session.end_profiling()

# Regrouper les durées par type d'opération
temps = defaultdict(list)

with open(fichier_profil) as f:
    evenements = json.load(f)

for evenement in evenements:
    if evenement.get("cat") != "Node":
        continue

    args = evenement.get("args", {})
    operation = args.get("op_name")

    if not operation:
        continue

    if not evenement.get("name", "").endswith(
        "_kernel_time"
    ):
        continue

    # Durée en microsecondes
    temps[operation].append(evenement["dur"])

total = sum(sum(v) for v in temps.values())

print("\n=== PROFILAGE CPU ===")
print(f"{'Operation':20s} {'Temps total (ms)':>18s} {'Part (%)':>12s}")

for operation, valeurs in sorted(
    temps.items(),
    key=lambda item: sum(item[1]),
    reverse=True
):
    duree_ms = sum(valeurs) / 1000
    part = 100 * sum(valeurs) / total if total else 0

    print(
        f"{operation:20s} "
        f"{duree_ms:18.3f} "
        f"{part:12.2f}"
    )

print("\nNombre d'exécutions mesurées : 100")
print("Fichier de profilage :", fichier_profil)
