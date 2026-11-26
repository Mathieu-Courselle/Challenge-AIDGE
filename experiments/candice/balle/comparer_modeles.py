from pathlib import Path
import csv
import time

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F

from compressai.zoo import (
    bmshj2018_factorized,
    bmshj2018_hyperprior,
)


MODELES = {
    "factorized": bmshj2018_factorized,
    "hyperprior": bmshj2018_hyperprior,
}

QUALITES = [1, 3, 5]


def sauvegarder_csv(chemin, lignes):
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        writer = csv.DictWriter(
            fichier,
            fieldnames=list(lignes[0]),
        )
        writer.writeheader()
        writer.writerows(lignes)


@torch.inference_mode()
def main():
    images = sorted(Path("images_validation").glob("*.png"))

    if not images:
        raise RuntimeError(
            "Aucune image PNG dans images_validation."
        )

    dossier = Path("comparaison_modeles_01")
    dossier.mkdir(exist_ok=False)

    torch.set_num_threads(1)

    print("Nombre d'images :", len(images), flush=True)

    details = []
    resume = []

    for nom, constructeur in MODELES.items():
        for qualite in QUALITES:
            print(
                f"\nChargement : {nom}, qualité {qualite}",
                flush=True,
            )

            net = constructeur(
                quality=qualite,
                metric="mse",
                pretrained=True,
            ).cpu().eval()

            net.update(force=True)

            configuration = dossier / f"{nom}_q{qualite}"
            configuration.mkdir()

            lignes = []

            for indice, chemin in enumerate(images):
                original = Image.open(chemin).convert("RGB")

                pixels = (
                    np.asarray(original, dtype=np.float32) / 255.0
                )

                x = torch.from_numpy(
                    pixels.transpose(2, 0, 1).copy()
                ).unsqueeze(0)

                h, w = x.shape[-2:]

                # Padding nécessaire à la chaîne complète.
                entree = F.pad(
                    x,
                    (0, (-w) % 64, 0, (-h) % 64),
                )

                # Échauffement hors chronométrage.
                if indice == 0:
                    for _ in range(3):
                        essai = net.compress(entree)
                        net.decompress(
                            essai["strings"], essai["shape"]
                        )

                debut = time.perf_counter()
                compresse = net.compress(entree)
                compression_ms = (
                    time.perf_counter() - debut
                ) * 1000

                debut = time.perf_counter()
                resultat = net.decompress(
                    compresse["strings"],
                    compresse["shape"],
                )
                decompression_ms = (
                    time.perf_counter() - debut
                ) * 1000

                reconstruction = resultat["x_hat"][:, :, :h, :w]

                assert reconstruction.shape == x.shape
                assert torch.isfinite(reconstruction).all()

                # Tous les flux sont comptés, y compris z
                # pour le modèle hyperprior.
                octets = sum(
                    len(flux)
                    for groupe in compresse["strings"]
                    for flux in groupe
                )

                mse = float(
                    torch.mean((x - reconstruction) ** 2)
                )

                psnr = (
                    -10 * np.log10(mse)
                    if mse > 0 else float("inf")
                )

                ligne = {
                    "modele": nom,
                    "qualite": qualite,
                    "image": chemin.name,
                    "pixels": h * w,
                    "octets_payload": octets,
                    "bpp": octets * 8 / (h * w),
                    "psnr_db": float(psnr),
                    "compression_ms": compression_ms,
                    "decompression_ms": decompression_ms,
                }

                lignes.append(ligne)
                details.append(ligne)

                # Sauvegarder toutes les reconstructions
                # pour pouvoir examiner les petits détails.
                tableau = (
                    reconstruction[0]
                    .permute(1, 2, 0)
                    .numpy()
                )

                tableau = (
                    tableau * 255
                ).round().clip(0, 255).astype(np.uint8)

                Image.fromarray(tableau).save(
                    configuration / chemin.name
                )

                print(
                    f"{indice + 1}/{len(images)} "
                    f"{chemin.name} : "
                    f"{ligne['bpp']:.3f} bpp, "
                    f"{psnr:.2f} dB",
                    flush=True,
                )

            bilan = {
                "modele": nom,
                "qualite": qualite,
                "nombre_images": len(lignes),
                "bpp_global": (
                    8 * sum(r["octets_payload"] for r in lignes)
                    / sum(r["pixels"] for r in lignes)
                ),
                "psnr_moyen_db": float(np.mean([
                    r["psnr_db"] for r in lignes
                ])),
                "compression_mediane_ms": float(np.median([
                    r["compression_ms"] for r in lignes
                ])),
                "decompression_mediane_ms": float(np.median([
                    r["decompression_ms"] for r in lignes
                ])),
            }

            resume.append(bilan)

            # Sauvegarder progressivement les résultats.
            sauvegarder_csv(dossier / "details.csv", details)
            sauvegarder_csv(dossier / "resume.csv", resume)

            del net

    print("\n--- BILAN ---")
    print("Modèle | Qualité | bpp | PSNR moyen | Compression médiane")

    for r in resume:
        print(
            f"{r['modele']} | "
            f"{r['qualite']} | "
            f"{r['bpp_global']:.4f} | "
            f"{r['psnr_moyen_db']:.2f} dB | "
            f"{r['compression_mediane_ms']:.2f} ms"
        )

    print("\nRésultats dans :", dossier)


if __name__ == "__main__":
    main()
