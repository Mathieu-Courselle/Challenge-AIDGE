from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

import aidge_core as ai
import aidge_backend_cpu
import aidge_onnx
import aidge_quantization as aq


# 1. Charger la convolution float32.
graphe = aidge_onnx.load_onnx("conv0_float.onnx")

graphe.compile(
    backend="cpu",
    datatype=ai.dtype.float32,
    dims=[[1, 3, 64, 64]],
)

# 2. Préparer les images de calibration.
archive = Path("batch_inputs.zip")

if not archive.exists():
    raise FileNotFoundError("Le fichier batch_inputs.zip est introuvable.")

calibration = []

with zipfile.ZipFile(archive) as fichiers:
    for nom in sorted(fichiers.namelist()):
        if not nom.lower().endswith(".png"):
            continue

        with fichiers.open(nom) as fichier:
            image = Image.open(fichier).convert("RGB")

        assert image.size == (64, 64), (
            f"{nom} : taille différente de 64 x 64"
        )

        pixels = np.asarray(image, dtype=np.float32) / 255.0
        pixels = pixels.transpose(2, 0, 1)[None, ...].copy()

        tenseur = ai.Tensor(pixels)
        tenseur.set_backend("cpu")
        tenseur.set_datatype(ai.dtype.float32)

        calibration.append(tenseur)

assert calibration, "Aucune image de calibration."

print("Nombre d'images de calibration :", len(calibration))

# 3. Définir les précisions souhaitées.
# Activations et poids : INT8.
# Biais et accumulation : INT32.
aq.auto_assign_node_precision(
    graphe,
    ai.dtype.int8,
    ai.dtype.int8,
    ai.dtype.int32,
)

# 4. Calibrer et simuler la quantification.
print("Début de la simulation INT8...")

aq.quantize_network(
    network=graphe,
    calibration_set=calibration,
    clipping_mode=aq.Clipping.MSE,
    rescale_inputs=True,
    equalize=False,
    no_quant=False,
    single_shift=False,
    fold_graph=True,
    fake_quantize=True,
    dequantize=True,
    verbose=True,
)

# Après transformation, recréer l'ordonnanceur.
ordonnanceur = ai.SequentialScheduler(graphe)

print("\nSimulation INT8 préparée.")
print("Opérateurs après transformation :")

for noeud in graphe.get_nodes():
    print("-", noeud.type())

print("\nCette étape ne sauvegarde pas encore de modèle quantifié.")
# 5. Comparer la convolution float32 et la simulation INT8.
image = Image.open("photo_0300724_000.png").convert("RGB")
assert image.size == (64, 64)

x = np.asarray(image, dtype=np.float32) / 255.0
x = x.transpose(2, 0, 1)[None, ...].copy()


def calculer(reseau, entree):
    tenseur = ai.Tensor(np.ascontiguousarray(entree))
    tenseur.set_backend("cpu")
    tenseur.set_datatype(ai.dtype.float32)

    scheduler = ai.SequentialScheduler(reseau)
    scheduler.forward(data=[tenseur])

    sorties = reseau.get_ordered_outputs()
    assert len(sorties) == 1

    noeud, indice = sorties[0]
    return np.array(
        noeud.get_operator().get_output(indice)
    ).copy()


# Charger une référence float32 indépendante.
reference = aidge_onnx.load_onnx("conv0_float.onnx")
reference.compile(
    backend="cpu",
    datatype=ai.dtype.float32,
    dims=[[1, 3, 64, 64]],
)

sortie_float = calculer(reference, x)

# rescale_inputs=True était utilisé pendant la PTQ :
# conserver ici l'entrée normalisée entre 0 et 1.
sortie_simulee = calculer(graphe, x)

assert sortie_float.shape == sortie_simulee.shape
assert np.isfinite(sortie_float).all()
assert np.isfinite(sortie_simulee).all()

# Calculer les erreurs en float64.
difference = (
    sortie_simulee.astype(np.float64)
    - sortie_float.astype(np.float64)
)

erreur_max = float(np.max(np.abs(difference)))
rmse = float(np.sqrt(np.mean(difference ** 2)))

niveau_reference = float(
    np.sqrt(np.mean(sortie_float.astype(np.float64) ** 2))
)

print("\n--- Comparaison des sorties ---")
print("Forme :", sortie_float.shape)
print("Plage float32 :", sortie_float.min(), sortie_float.max())
print("Plage INT8 simulée :", sortie_simulee.min(), sortie_simulee.max())
print("Erreur absolue maximale :", erreur_max)
print("RMSE :", rmse)

if niveau_reference > 0:
    print("Erreur relative RMS (%) :", 100 * rmse / niveau_reference)

np.save("conv0_sortie_float.npy", sortie_float)
np.save("conv0_sortie_int8_simulee.npy", sortie_simulee)
# 6. Tester sur des images absentes de la calibration.
import hashlib

# Empreintes des fichiers ayant servi à la calibration.
with zipfile.ZipFile("batch_inputs.zip") as fichiers:
    empreintes_calibration = {
        hashlib.sha256(fichiers.read(nom)).hexdigest()
        for nom in fichiers.namelist()
        if nom.lower().endswith(".png")
    }

chemins = sorted(Path("images_validation").glob("*.png"))

if not chemins:
    raise RuntimeError(
        "Ajoute des images PNG dans le dossier images_validation."
    )

resultats = []

print("\n--- Validation sur de nouvelles images ---")

for chemin in chemins:
    empreinte = hashlib.sha256(chemin.read_bytes()).hexdigest()

    if empreinte in empreintes_calibration:
        print("Ignorée, déjà utilisée en calibration :", chemin.name)
        continue

    image = Image.open(chemin).convert("RGB")

    if image.size != (64, 64):
        print("Ignorée, taille différente de 64x64 :", chemin.name)
        continue

    entree = np.asarray(image, dtype=np.float32) / 255.0
    entree = entree.transpose(2, 0, 1)[None, ...].copy()

    # Réutiliser les graphes déjà préparés :
    # aucune nouvelle calibration dans cette boucle.
    sortie_ref = calculer(reference, entree).astype(np.float64)
    sortie_quant = calculer(graphe, entree).astype(np.float64)

    assert sortie_ref.shape == sortie_quant.shape
    assert np.isfinite(sortie_ref).all()
    assert np.isfinite(sortie_quant).all()

    ecart = sortie_quant - sortie_ref

    rmse_image = float(np.sqrt(np.mean(ecart ** 2)))
    niveau = float(np.sqrt(np.mean(sortie_ref ** 2)))
    maximum = float(np.max(np.abs(ecart)))

    relatif = 100 * rmse_image / niveau if niveau > 0 else None

    resultats.append({
        "image": chemin.name,
        "rmse": rmse_image,
        "erreur_max": maximum,
        "erreur_relative_pct": relatif,
    })

    relatif_texte = (
        f"{relatif:.2f} %" if relatif is not None else "non définie"
    )

    print(
        f"{chemin.name} : "
        f"RMSE={rmse_image:.6f}, "
        f"erreur max={maximum:.6f}, "
        f"erreur relative={relatif_texte}"
    )

if not resultats:
    raise RuntimeError(
        "Aucune nouvelle image valide : vérifie le contenu du dossier."
    )

import json

Path("resultats_validation_int8.json").write_text(
    json.dumps(resultats, indent=2),
    encoding="utf-8",
)

print("\nNombre d'images testées :", len(resultats))
print("Résultats enregistrés dans resultats_validation_int8.json")
