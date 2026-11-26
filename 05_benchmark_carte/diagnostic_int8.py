"""Diagnostic de la perte int8 de l'encodeur g_a (qualites 6, 7, 8), SANS entrainement.

Constat precedent (quantif_int8_qualites.py) : poids int8 seuls = perte negligeable ; encodeur complet en int8 = -1,8 a -2,5 points
de PSNR x SSIM. La perte vient donc des ENTREES des convolutions (quantification des activations). Ce script cherche, sans
entrainer, comment la reduire :

  A. calibration : echelle d'entree = percentile 99,9 / 99,99 / 99,999 / maximum (moyenne sur les images de calibration)
  B. sensibilite : quelle convolution coute le plus ? (on quantifie en int8 l'entree d'UNE seule couche, les autres restent flottantes)
  C. couche en 16 bits : tout en int8 SAUF l'entree de la couche k, gardee en 16 bits (poids int8 partout)

Poids int8 partout (une echelle par canal de sortie), comme sur la carte ; decodeur g_s toujours flottant.
Memes images de mesure que metriques_concours.py (Random(1).sample) ; calibration sur train/.

Usage (venv-cai actif, dans 05_benchmark_carte) :
    python3 diagnostic_int8.py [N=50] [qualites=6,7,8] [racine_dataset]
Par defaut la racine est /mnt/d/deepgreen/Dataset (disque D: monte : sudo mount -t drvfs D: /mnt/d).
Sorties : tableaux a l'ecran et diagnostic_int8.csv"""
import sys, os, glob, random, math, csv, time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
import compressai.zoo as zoo

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
QS = [int(q) for q in (sys.argv[2] if len(sys.argv) > 2 else "6,7,8").split(",")]
RACINE = sys.argv[3] if len(sys.argv) > 3 else "/mnt/d/deepgreen/Dataset"
N_CALIB = 20
PERCENTILES = [99.9, 99.99, 99.999, 100.0]
P_DEFAUT = 99.99
CSV = "diagnostic_int8.csv"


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


def niveau(v):
    return "Legendaire" if v > 35 else "Or" if v > 30 else "Argent" if v > 20 else "Bronze" if v > 15 else "-"


# ---------------------------------------------------------------- fausse quantification
ETAT = {"calib": False}
QP = torch.tensor([p / 100.0 for p in PERCENTILES])


def fait_hook():
    def hook(mod, inp):
        x = inp[0]
        if ETAT["calib"]:
            v = x.detach().abs().flatten().float()
            if v.numel() > 1000000:
                v = v[:: v.numel() // 1000000 + 1]
            mod._cal.append(torch.quantile(v, QP))
            return None
        if mod._qmax:
            s = mod._amax / mod._qmax
            return (torch.clamp(torch.round(x / s), -mod._qmax, mod._qmax) * s,)
        return None
    return hook


def poids_q(m, bits=8):
    qmax = 2 ** (bits - 1) - 1
    w = m._w0
    s = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12) / qmax
    return torch.clamp(torch.round(w / s), -qmax, qmax) * s


def regle(convs, poids_int8, bits_entrees, amax):
    """bits_entrees : liste (une valeur par convolution) ; None = entree flottante"""
    for m, b, a in zip(convs, bits_entrees, amax):
        m.weight.data.copy_(poids_q(m) if poids_int8 else m._w0)
        m._qmax = (2 ** (b - 1) - 1) if b else 0
        m._amax = a


def evalue(net, imgs):
    ps, s7, sg = [], [], []
    for im in imgs:
        x = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            o = net.compress(x)
            r = net.decompress(o["strings"], o["shape"])["x_hat"].clamp(0, 1)
        rec = r[0].permute(1, 2, 0).numpy()
        ps.append(psnr(im, rec)); s7.append(ssim(im, rec, False)); sg.append(ssim(im, rec, True))
    p, a, g = np.mean(ps), np.mean(s7), np.mean(sg)
    return dict(psnr=p, ssim7=a, prod7=p * a, prodg=p * g)


def main():
    test, train = liste(os.path.join(RACINE, "test")), liste(os.path.join(RACINE, "train"))
    if not test:
        sys.exit("aucune image PNG dans %s/test : monter D: (sudo mount -t drvfs D: /mnt/d) ou donner la racine en 3e argument" % RACINE)
    choix = random.Random(1).sample(test, N)
    imgs = [charge(f) for f in choix]
    pool = train if len(train) >= N_CALIB else [f for f in test if f not in set(choix)]
    calib = [charge(f) for f in random.Random(0).sample(pool, N_CALIB)]
    print("dataset :", RACINE, "| mesure : %d images de test | calibration : %d images" % (len(imgs), len(calib)))
    print("seuils PSNR x SSIM : Or >30 | Legendaire >35 (niveau = pire des deux SSIM)\n")

    lignes = []

    def note(q, groupe, nom, r, ref):
        lignes.append((q, groupe, nom, r["psnr"], r["ssim7"], r["prod7"], r["prodg"], r["prod7"] - ref["prod7"]))
        print("   %-44s PSNR %5.2f | PSNRxSSIM 7x7 %5.2f (%+.2f) gauss %5.2f -> %s" % (
            nom, r["psnr"], r["prod7"], r["prod7"] - ref["prod7"], r["prodg"], niveau(min(r["prod7"], r["prodg"]))))

    for q in QS:
        t0 = time.time()
        net = zoo.bmshj2018_factorized(quality=q, pretrained=True).eval(); net.update(force=True)
        convs = [m for m in net.g_a.modules() if isinstance(m, nn.Conv2d)]
        for m in convs:
            m._w0 = m.weight.data.clone(); m._cal = []; m._qmax = 0; m._amax = 1.0
            m.register_forward_pre_hook(fait_hook())
        nc = len(convs)
        regle(convs, False, [None] * nc, [1.0] * nc)
        ETAT["calib"] = True
        with torch.no_grad():
            for im in calib:
                net(torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0))
        ETAT["calib"] = False
        amax = {}   # percentile -> liste des echelles par couche (moyenne sur les images)
        for k, p in enumerate(PERCENTILES):
            amax[p] = [max(torch.stack(m._cal)[:, k].mean().item(), 1e-8) for m in convs]
        print("qualite %d : %d convolutions dans g_a ; entrees (percentile 99,99) : %s" % (
            q, nc, " | ".join("%.2f" % a for a in amax[P_DEFAUT])))

        regle(convs, False, [None] * nc, amax[P_DEFAUT])
        ref = evalue(net, imgs)
        note(q, "ref", "float (reference)", ref, ref)

        print("  A. calibration des echelles d'entree (4 couches en int8, poids int8)")
        for p in PERCENTILES:
            regle(convs, True, [8] * nc, amax[p])
            note(q, "A calibration", "percentile %s" % ("maximum" if p == 100.0 else p), evalue(net, imgs), ref)

        print("  B. sensibilite : entree int8 d'UNE seule couche (poids int8 partout)")
        for k in range(nc):
            b = [None] * nc; b[k] = 8
            regle(convs, True, b, amax[P_DEFAUT])
            note(q, "B une couche int8", "couche %d seule (%s)" % (k + 1, tuple(convs[k].weight.shape)), evalue(net, imgs), ref)

        print("  C. tout en int8 SAUF l'entree de la couche k, gardee en 16 bits")
        for k in range(nc):
            b = [8] * nc; b[k] = 16
            regle(convs, True, b, amax[P_DEFAUT])
            note(q, "C couche k en 16 bits", "couche %d en 16 bits, les autres int8" % (k + 1), evalue(net, imgs), ref)
        regle(convs, False, [None] * nc, [1.0] * nc)
        print("   (%.0f s)\n" % (time.time() - t0))

    print("| Qualite | Test | PSNR (dB) | PSNR x SSIM (7x7) | PSNR x SSIM (gauss) | Perte vs float | Niveau |")
    print("|---|---|---|---|---|---|---|")
    for q, g, nom, p, s7, p7, pg, d in lignes:
        print("| %d | %s : %s | %.2f | %.2f | %.2f | %+.2f | %s |" % (q, g, nom, p, p7, pg, d, niveau(min(p7, pg))))
    with open(CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qualite", "groupe", "test", "psnr", "ssim7", "psnr_x_ssim7", "psnr_x_ssim_gauss", "perte_vs_float"])
        for q, g, nom, p, s7, p7, pg, d in lignes:
            w.writerow([q, g, nom, "%.3f" % p, "%.4f" % s7, "%.3f" % p7, "%.3f" % pg, "%.3f" % d])
    print("\nEcrit :", CSV)


if __name__ == "__main__":
    main()
