# Codeur q8 élagué à 128 canaux — CPU + FPGA (version livrée le 26/11/2026)

Modèle : bmshj2018-factorized qualité 8 (CompressAI), affiné sur `DataSet/train` pour PSNR × SSIM à débit
constant ; codeur g_a élagué de 192 à 128 canaux cachés puis réentraîné (distillation + QAT int8, gamma du GDN <= 1e-3 mis à zéro pendant l'entraînement). Le décodeur
(au sol) garde ses 192 canaux. Même architecture de codeur que la q3 : **même circuit FPGA v2**.

| Fichier | Rôle |
|---|---|
| `fpga.bin` | circuit v2 (2 accélérateurs × 64 canaux de conv2), **identique** à `build/aidge_locod_v2/fpga.bin` (timing validé, déjà testé sur la carte) |
| `locod-cpu` | programme carte (SDK PetaLinux, `-O2 -pipe -g -DTARGET_pynqz2`, avec `locod.c`) |
| `canaux_latents.json` | 275 canaux actifs sur 320 + médianes des 45 canaux morts |
| `quantif_resultats.json` | échelles int8 et qualité attendue (PC, 1 248 images de test) |
| `sol/` | modèle affiné (`modele_q8n128.pth.tar`), décodeur au sol renforcé (`decodeur_sol_q8n128.pth.tar`) et `evaluer_latents_q8.py` : décodage et métriques au sol |

## Sur la carte (root)
```bash
fpgautil -b fpga.bin
chmod +x locod-cpu
./locod-cpu                          # image de test intégrée : modes A à E + vérifications (doit finir par OK)
./locod-cpu --flux test/*.png        # série d'images -> latents_flux.bin (275 x 4x4 float32 par image)
```

## Au sol (le décodeur DOIT être le modèle affiné, pas CompressAI d'origine)
```bash
cd sol
python3 evaluer_latents_q8.py ../latents_flux.bin ../canaux_latents.json test/*.png --ckpt modele_q8n128.pth.tar \
        --decodeur decodeur_sol_q8n128.pth.tar      # decodeur au sol renforce (meme taux)
```
(mêmes images, dans le même ordre que sur la carte ; affiche le taux réel, PSNR, SSIM et PSNR × SSIM).

## Vérifié
- PC et ARM (QEMU) : B, C, D et E identiques bit à bit ; D = référence Python int8 (écart 0) ; A = Python flottant.
- Qualité attendue (PC, 1 248 images, SSIM fenêtre uniforme 7×7) : **PSNR × SSIM 36,69** (SSIM gaussien 36,63),
  PSNR 38,23 dB, SSIM 0,9597, **taux 8,85 %** (2,113 bpp). Modèle q8 d'origine en int8 : 35,76 / 8,86 %.
- **Non mesuré sur la carte.** Durée estimée : ≈ 0,065 à 0,07 s pour une image (mode D), ≈ 0,06 s en flux (GDN allégé : 12 616 gamma non nuls, moins que la q3).
- Décodeur au sol renforcé (`--decodeur`, g_s affiné + post-traitement résiduel 6 couches, entraîné sur
  DataSet/train à partir des latents int8 exacts de la carte ; codeur, modèle d'entropie et taux inchangés) :
  **PSNR × SSIM 36,88** sur les 1 248 images de test (PSNR 38,37 dB, SSIM 0,9611), contre 36,69 sans.
