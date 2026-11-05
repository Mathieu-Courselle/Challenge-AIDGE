
from pathlib import Path
from collections import defaultdict
import json
import time

import numpy as np
import onnxruntime as ort


# ============================================================
# CONFIGURATION
# ============================================================

MODELE = "run01/gs.onnx"

DOSSIER_RESULTATS = Path("profilage_decodeur_float32")
DOSSIER_RESULTATS.mkdir(exist_ok=True)

N_WARMUP = 10
N_MESURES = 100

FORME_ENTREE = (1, 192, 4, 4)


# ============================================================
# CREATION DE LA SESSION ONNX RUNTIME
# ============================================================

options = ort.SessionOptions()

# Un seul thread CPU pour faciliter les comparaisons
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1

# Pas d'optimisation du graphe : on conserve les operateurs
# du modele ONNX pour identifier leur cout individuel
options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_DISABLE_ALL
)

# Activation du profilage
options.enable_profiling = True
options.profile_file_prefix = str(
    DOSSIER_RESULTATS / "profil_decodeur"
)

session = ort.InferenceSession(
    MODELE,
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

entree = session.get_inputs()[0]
sortie = session.get_outputs()[0]

print("=== MODELE ===")
print("Fichier :", MODELE)
print("Entree :", entree.name, entree.shape)
print("Sortie :", sortie.name, sortie.shape)

assert tuple(entree.shape) == FORME_ENTREE, (
    f"Dimensions inattendues : {entree.shape}"
)


# ============================================================
# GENERATION DE L'ENTREE FLOAT32
# ============================================================

rng = np.random.default_rng(42)

x = rng.standard_normal(
    FORME_ENTREE
).astype(np.float32)

donnees = {entree.name: x}


# ============================================================
# ECHAUFFEMENT
# ============================================================

print("\n=== ECHAUFFEMENT ===")

for _ in range(N_WARMUP):
    session.run(None, donnees)

print(f"{N_WARMUP} executions terminees")


# ============================================================
# MESURES DE LATENCE
# ============================================================

print("\n=== MESURES CPU ===")

temps = []

for _ in range(N_MESURES):
    debut = time.perf_counter()

    session.run(None, donnees)

    duree = time.perf_counter() - debut
    temps.append(duree * 1000)

temps = np.array(temps)

print(f"Nombre de mesures : {N_MESURES}")
print(f"Temps moyen : {temps.mean():.4f} ms")
print(f"Temps median : {np.median(temps):.4f} ms")
print(f"Temps minimum : {temps.min():.4f} ms")
print(f"Temps maximum : {temps.max():.4f} ms")
print(f"Ecart-type : {temps.std():.4f} ms")


# ============================================================
# RECUPERATION DU PROFIL ONNX RUNTIME
# ============================================================

chemin_profil = session.end_profiling()

print("\nProfil enregistre :", chemin_profil)

with open(chemin_profil, "r") as f:
    evenements = json.load(f)


# ============================================================
# ANALYSE PAR TYPE D'OPERATION
# ============================================================

temps_par_operation = defaultdict(float)
nombre_par_operation = defaultdict(int)

temps_par_noeud = defaultdict(float)
nombre_par_noeud = defaultdict(int)

for evenement in evenements:

    if evenement.get("cat") != "Node":
        continue

    if not evenement.get("name", "").endswith(
        "_kernel_time"
    ):
        continue

    args = evenement.get("args", {})

    operation = args.get("op_name", "Inconnu")
    nom_noeud = evenement.get("name", "Inconnu")

    # ONNX Runtime donne les durees en microsecondes
    duree_ms = evenement.get("dur", 0) / 1000.0

    temps_par_operation[operation] += duree_ms
    nombre_par_operation[operation] += 1

    temps_par_noeud[nom_noeud] += duree_ms
    nombre_par_noeud[nom_noeud] += 1


# ============================================================
# AFFICHAGE PAR TYPE D'OPERATION
# ============================================================

total = sum(temps_par_operation.values())

print("\n=== PROFILAGE CPU ===")

print(
    f"{'Operation':<22}"
    f"{'Temps total (ms)':>20}"
    f"{'Part (%)':>14}"
)

for operation, duree in sorted(
    temps_par_operation.items(),
    key=lambda item: item[1],
    reverse=True,
):
    pourcentage = (
        duree / total * 100 if total > 0 else 0
    )

    print(
        f"{operation:<22}"
        f"{duree:>20.3f}"
        f"{pourcentage:>14.2f}"
    )


# ============================================================
# CLASSEMENT DES NOEUDS LES PLUS COUTEUX
# ============================================================

print("\n=== NOEUDS LES PLUS COUTEUX ===")

print(
    f"{'Noeud':<55}"
    f"{'Moyenne (us)':>16}"
    f"{'Executions':>14}"
)

for nom, duree in sorted(
    temps_par_noeud.items(),
    key=lambda item: item[1],
    reverse=True,
):
    executions = nombre_par_noeud[nom]

    moyenne_us = (
        duree * 1000 / executions
        if executions > 0 else 0
    )

    print(
        f"{nom:<55}"
        f"{moyenne_us:>16.2f}"
        f"{executions:>14}"
    )


# ============================================================
# SAUVEGARDE DES RESULTATS
# ============================================================

resultats = {
    "modele": MODELE,
    "forme_entree": list(FORME_ENTREE),
    "warmup": N_WARMUP,
    "mesures": N_MESURES,
    "latence_moyenne_ms": float(temps.mean()),
    "latence_mediane_ms": float(np.median(temps)),
    "latence_min_ms": float(temps.min()),
    "latence_max_ms": float(temps.max()),
    "latence_ecart_type_ms": float(temps.std()),
    "operations": {},
    "noeuds": {},
}

for operation, duree in temps_par_operation.items():
    resultats["operations"][operation] = {
        "temps_total_ms": duree,
        "part_pourcent": (
            duree / total * 100 if total > 0 else 0
        ),
        "nombre_executions": nombre_par_operation[
            operation
        ],
    }

for nom, duree in temps_par_noeud.items():
    executions = nombre_par_noeud[nom]

    resultats["noeuds"][nom] = {
        "temps_total_ms": duree,
        "temps_moyen_us": (
            duree * 1000 / executions
            if executions > 0 else 0
        ),
        "nombre_executions": executions,
    }

chemin_json = (
    DOSSIER_RESULTATS / "resultats_profilage.json"
)

with open(chemin_json, "w") as f:
    json.dump(resultats, f, indent=4)

print("\n=== TERMINE ===")
print("Resultats JSON :", chemin_json)
print("Profil ONNX Runtime :", chemin_profil)
