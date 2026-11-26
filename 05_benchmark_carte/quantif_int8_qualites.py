"""Perte due a l'int8 pour les qualites 3 a 8 de bmshj2018_factorized, avec les metriques du concours.

Question : si l'encodeur g_a passe en int8 (comme sur la carte), que devient PSNR x SSIM pour les qualites 6, 7, 8 ?
(la qualite 3 sert de verification : on doit retrouver l'ordre de grandeur deja mesure)

Ce qui est quantifie (comme sur la chaine cible) : poids et entrees des 4 convolutions de g_a.
Ce qui reste en flottant : GDN, biais, modele d'entropie / codage, et le decodeur g_s (il tourne sur le PC).
Methode "fausse quantification" symetrique : poids int8 avec une echelle par canal de sortie ; entrees int8 avec une
echelle par couche, fixee sur N_CALIB images de calibration (percentile 99,99 %), prises dans train/ ;
la mesure se fait sur les memes images de test/ que metriques_concours.py (Random(1).sample), donc les valeurs
flottantes sont directement comparables a son tableau.

IMPORTANT : c'est de la quantification SANS entrainement (PTQ). Avec le modele de qualite 3, le PTQ coute environ 1,4 dB ;
l'entrainement conscient de la quantification (QAT, affiner_qat.py) ramene la perte a presque rien. Les chiffres PTQ sont donc
une borne basse : si le PTQ passe le seuil, c'est gagne ; sinon il faut faire un QAT pour cette qualite.

Variantes :
  float                          : reference
  encodeur int8 (PTQ)            : g_a quantifie, g_s flottant  -> c'est la chaine de la carte
  encodeur + decodeur int8 (PTQ) : pour information
  encodeur int8, poids seuls     : seuls les poids de g_a sont quantifies (entrees flottantes) -> isole l'effet des entrees

Usage (venv-cai actif, dans 05_benchmark_carte) :
    python3 quantif_int8_qualites.py [N=50] [qualites=3,6,7,8] [racine_dataset]
La racine du dataset contient test/ et train/ (par defaut D:\\deepgreen\\Dataset si present, sinon Telechargements).
Sorties : tableau a l'ecran et quantif_int8_qualites.csv"""
import sys, os, glob, random, math, csv, time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
import compressai.zoo as zoo

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
QS = [int(q) for q in (sys.argv[2] if len(sys.argv) > 2 else "3,6,7,8").split(",")]
if len(sys.argv) > 3:
    RACINE = sys.argv[3]
else:
    RACINE = "/mnt/d/deepgreen/Dataset"
    if not os.path.isdir(os.path.join(RACINE, "test")):
        RACINE = "/mnt/c/Users/hugop/Downloads/DataSet/DataSet"
N_CALIB = 20
CSV = "quantif_int8_qualites.csv"
QMAX = 127


def liste(d):
    return sorted(glob.glob(os.path.join(d, "**", "*.png"), recursive=True))


def charge(f):
    return np.asarray(ImageOps.fit(Image.open(f).convert("RGB"), (64, 64), Image.LANCZOS), dtype=np.float32) / 255.0


# ---------------------------------------------------------------- metriques (identiques a metriques_concours.py)
def _filtre(x, k):
    from numpy.lib.stride_tricks import sliding_window_view as sw
    x = sw(x, len(k), axis=0); x = (x * k).sum(-1)
    x = sw(x, len(k), axis=1); return (x * k).sum(-1)


def ssim(a, b, gauss):
    if gauss:
        t = np.arange(11) - 5; k = np.exp(-t ** 2 / (2 * 1.5 ** 2)); k /= k.sum()
    else:
        k = np.ones(7) / 7
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    out = []
    for c in range(3):
        x, y = a[:, :, c].astype(np.float64), b[:, :, c].astype(np.float64)
        mx, my = _filtre(x, k), _filtre(y, k)
        sxx, syy, sxy = _filtre(x * x, k) - mx * mx, _filtre(y * y, k) - my * my, _filtre(x * y, k) - mx * my
        if not gauss:
            cov = 49.0 / 48.0; sxx, syy, sxy = sxx * cov, syy * cov, sxy * cov
        out.append((((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))).mean())
    return float(np.mean(out))


def psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b) ** 2)); return 99.0 if m == 0 else 10 * math.log10(1.0 / m)


# ---------------------------------------------------------------- fausse quantification
ETAT = {"calib": False}


def fait_hook():
    def hook(mod, inp):
        x = inp[0]
        if ETAT["calib"]:
            v = x.detach().abs().flatten()
            if v.numel() > 1000000:
                v = v[:: v.numel() // 1000000 + 1]
            mod._cal.append(torch.quantile(v.float(), 0.9999).item())
            return None
        if mod._q_entrees:
            s = mod._amax / QMAX
            return (torch.clamp(torch.round(x / s), -QMAX, QMAX) * s,)
        return None
    return hook


def poids_q(m):
    w = m._w0
    dims = (0, 2, 3) if isinstance(m, nn.ConvTranspose2d) else (1, 2, 3)
    s = w.abs().amax(dim=dims, keepdim=True).clamp_min(1e-12) / QMAX
    return torch.clamp(torch.round(w / s), -QMAX, QMAX) * s


def regle(convs_enc, convs_dec, enc_poids, enc_entrees, dec):
    for m in convs_enc:
        m.weight.data.copy_(poids_q(m) if enc_poids else m._w0)
        m._q_entrees = enc_entrees
    for m in convs_dec:
        m.weight.data.copy_(poids_q(m) if dec else m._w0)
        m._q_entrees = dec


VARIANTES = [
    ("float (reference)",              (False, False, False)),
    ("encodeur int8 (PTQ) = carte",    (True, True, False)),
    ("encodeur int8, poids seuls",     (True, False, False)),
    ("encodeur + decodeur int8 (PTQ)", (True, True, True)),
]


def evalue(net, imgs):
    ps, s7, sg, by = [], [], [], []
    for im in imgs:
        x = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            o = net.compress(x)
            r = net.decompress(o["strings"], o["shape"])["x_hat"].clamp(0, 1)
        rec = r[0].permute(1, 2, 0).numpy()
        by.append(sum(len(s) for s in o["strings"][0]))
        ps.append(psnr(im, rec)); s7.append(ssim(im, rec, False)); sg.append(ssim(im, rec, True))
    p, a, g, b = np.mean(ps), np.mean(s7), np.mean(sg), np.mean(by)
    return dict(octets=b, taux=100 * b / 12288, psnr=p, ssim7=a, ssimg=g, prod7=p * a, prodg=p * g)


def niveau(v):
    return "Legendaire" if v > 35 else "Or" if v > 30 else "Argent" if v > 20 else "Bronze" if v > 15 else "-"


def main():
    test = liste(os.path.join(RACINE, "test"))
    train = liste(os.path.join(RACINE, "train"))
    if not test:
        sys.exit("aucune image PNG dans %s/test : donner la racine du dataset en 3e argument" % RACINE)
    choix = random.Random(1).sample(test, N)                      # memes images que metriques_concours.py
    imgs = [charge(f) for f in choix]
    pool = train if len(train) >= N_CALIB else [f for f in test if f not in set(choix)]
    calib = [charge(f) for f in random.Random(0).sample(pool, N_CALIB)]
    print("dataset :", RACINE, "| mesure : %d images de test | calibration : %d images (%s)" % (
        len(imgs), len(calib), "train" if pool is train else "test, autres images"))
    print("seuils : PSNR x SSIM  Argent >20 | Or >30 | Legendaire >35\n")

    lignes = []
    for q in QS:
        t0 = time.time()
        net = zoo.bmshj2018_factorized(quality=q, pretrained=True).eval(); net.update(force=True)
        convs_enc = [m for m in net.g_a.modules() if isinstance(m, nn.Conv2d)]
        convs_dec = [m for m in net.g_s.modules() if isinstance(m, nn.ConvTranspose2d)]
        for m in convs_enc + convs_dec:
            m._w0 = m.weight.data.clone(); m._cal = []; m._amax = 1.0; m._q_entrees = False
            m.register_forward_pre_hook(fait_hook())
        regle(convs_enc, convs_dec, False, False, False)
        ETAT["calib"] = True
        with torch.no_grad():
            for im in calib:
                net(torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0))
        ETAT["calib"] = False
        for m in convs_enc + convs_dec:
            m._amax = max(sum(m._cal) / len(m._cal), 1e-8)
        n_enc = sum(m.weight.numel() for m in convs_enc)
        print("qualite %d : g_a = %d convolutions, %d poids (int8 : %.0f ko)" % (q, len(convs_enc), n_enc, n_enc / 1024))
        ref = None
        for nom, (ep, ee, dd) in VARIANTES:
            regle(convs_enc, convs_dec, ep, ee, dd)
            r = evalue(net, imgs)
            ref = ref or r
            lignes.append((q, nom, r, r["prod7"] - ref["prod7"], r["psnr"] - ref["psnr"]))
            print("   %-32s PSNR %5.2f (%+.2f) | SSIM %.4f | octets %6.1f (%.1f %%) | PSNRxSSIM 7x7 %5.2f (%+.2f) gauss %5.2f -> %s" % (
                nom, r["psnr"], r["psnr"] - ref["psnr"], r["ssim7"], r["octets"], r["taux"], r["prod7"],
                r["prod7"] - ref["prod7"], r["prodg"], niveau(min(r["prod7"], r["prodg"]))))
        regle(convs_enc, convs_dec, False, False, False)
        print("   (%.0f s)\n" % (time.time() - t0))

    print("| Qualite | Variante | PSNR (dB) | SSIM 7x7 | Taux | PSNR x SSIM (7x7) | PSNR x SSIM (gauss) | Perte vs float | Niveau |")
    print("|---|---|---|---|---|---|---|---|---|")
    for q, nom, r, d, dp in lignes:
        print("| %d | %s | %.2f | %.4f | %.1f %% | %.2f | %.2f | %+.2f | %s |" % (
            q, nom, r["psnr"], r["ssim7"], r["taux"], r["prod7"], r["prodg"], d, niveau(min(r["prod7"], r["prodg"]))))
    with open(CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qualite", "variante", "octets", "taux_pct", "psnr", "ssim7", "ssim_gauss", "psnr_x_ssim7", "psnr_x_ssim_gauss", "perte_vs_float"])
        for q, nom, r, d, dp in lignes:
            w.writerow([q, nom, "%.1f" % r["octets"], "%.2f" % r["taux"], "%.3f" % r["psnr"], "%.4f" % r["ssim7"],
                        "%.4f" % r["ssimg"], "%.3f" % r["prod7"], "%.3f" % r["prodg"], "%.3f" % d])
    print("\nEcrit :", CSV)
    print("Rappel : PTQ = sans entrainement. Si 'encodeur int8 = carte' passe sous un seuil, un QAT pour cette qualite est la suite.")


if __name__ == "__main__":
    main()
