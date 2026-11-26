import inspect

import aidge_core
import aidge_backend_cpu
import aidge_onnx

print("Chargement du module de quantification...")

import aidge_quantization as aq

print("Module chargé :", aq.__file__)

# Lire les fonctions réellement disponibles dans ta version.
for nom in (
    "quantizability_report",
    "auto_assign_node_precision",
    "quantize_network",
):
    fonction = getattr(aq, nom, None)

    print("\n---", nom, "---")

    if fonction is None:
        print("Fonction absente de cette version.")
        continue

    try:
        print("Signature :", inspect.signature(fonction))
    except (TypeError, ValueError):
        pass

    print(inspect.getdoc(fonction))

# Examiner l'encodeur sans le quantifier.
print("\nChargement de l'encodeur Ballé...")
graphe = aidge_onnx.load_onnx("run01/ga.onnx")

rapport = getattr(aq, "quantizability_report", None)

if rapport is not None:
    print("\nRapport de compatibilité avec la quantification :")
    resultat = rapport(graphe)

    if resultat is not None:
        print(resultat)
else:
    print("Rapport automatique indisponible dans cette version.")
