"""Methode de quantification int8 de l'equipe (echelle PAR CANAL d'entree) + canaux actifs, qualites 3, 7, 8.

Reproduit la methode decrite par l'equipe pour l'encodeur g_a (conv0, conv2, conv4, conv6) :
  conv0          : pas d'echelle d'activation (pixels entiers 0..255), poids int16 (une echelle par canal de sortie) -> exact
  conv2/4/6      : echelle par canal d'entree  s_a[c] = percentile 99,99 de |activation| / 127, mesure sur N_CALIB images de train
                   (tous les pixels) ; compensee dans les poids  w'[o][c] = w[o][c] * s_a[c] ; puis poids int8 symetriques par
                   canal de sortie s_w[o] = max|w'[o]| / 127 ; activation = arrondi(x / s_a[c]) ; GDN, decodeur g_s : flottants.
Comparaisons : maximum et percentile 99,999 a la place du 99,99 (pour verifier le constat de l'equipe).
Compte aussi les canaux ACTIFS de y (symboles arrondis non nuls, autour de la mediane du modele d'entropie) sur tout test/ :
en qualite 3 on doit retrouver environ 53 canaux sur 192 (controle de la definition).
Mesure : N images de test (Random(1).sample), memes metriques que metriques_concours.py + octets reels (compress).

Usage (venv-cai actif, dans 05_benchmark_carte) :
    python3 int8_par_canal.py [N=200] [qualites=3,7,8] [racine_dataset] [N_CALIB=1000]
Memoire : environ 0,5 Go pour 1000 images de calibration (mettre 300 si WSL manque de memoire).
Sorties : tableaux a l'ecran, int8_par_canal.csv"""
import sys, os, glob, random, math, csv, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
import compressai.zoo as zoo

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
QS = [int(q) for q in (sys.argv[2] if len(sys.argv) > 2 else "3,7,8").split(",")]
RACINE = sys.argv[3] if len(sys.argv) > 3 else "/mnt/d/deepgreen/Dataset"
N_CALIB = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
CSV = "int8_par_canal.csv"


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




# ---------------------------------------------------------------- quantification par canal
ETAT = {"stock": None}


def fait_hook():
    def hook(mod, inp):
        x = inp[0]
        if ETAT["stock"] is not None:
            if id(mod) in ETAT["stock"]:                      # conv0 : pas d'echelle d'activation
                ETAT["stock"][id(mod)].append(x.detach().abs().reshape(x.shape[1], -1).half())
            return None
        if mod._sa is not None:
            return (torch.clamp(torch.round(x / mod._sa), -127, 127),)
        return None
    return hook


def regle(convs, mode, stats=None):
    """mode None = flottant ; sinon cle de stats : 'p9999', 'p99999', 'max'"""
    c0 = convs[0]
    if mode is None:
        c0.weight.data.copy_(c0._w0)
    else:   # conv0 : poids int16, une echelle par canal de sortie ; entree exacte
        s = c0._w0.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12) / 32767
        c0.weight.data.copy_(torch.round(c0._w0 / s) * s)
    for m in convs[1:]:
        if mode is None:
            m.weight.data.copy_(m._w0); m._sa = None
            continue
        sa = (stats[id(m)][mode] / 127).clamp_min(1e-8)
        w1 = m._w0 * sa.view(1, -1, 1, 1)                            # compensation de l'echelle dans les poids
        sw = w1.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12) / 127
        m.weight.data.copy_(torch.round(w1 / sw).clamp(-127, 127) * sw)
        m._sa = sa.view(1, -1, 1, 1)


def mesure_canaux(net, convs, calib):
    ETAT["stock"] = {id(m): [] for m in convs[1:]}
    regle(convs, None)
    with torch.no_grad():
        for im in calib:
            net.g_a(torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0))
    stats = {}
    qs = torch.tensor([0.9999, 0.99999])
    for m in convs[1:]:
        v = torch.cat(ETAT["stock"][id(m)], dim=1)                   # (canaux, pixels de toutes les images)
        p = torch.stack([torch.quantile(v[c].float(), qs) for c in range(v.shape[0])])
        stats[id(m)] = {"p9999": p[:, 0], "p99999": p[:, 1], "max": v.float().amax(dim=1)}
    ETAT["stock"] = None
    return stats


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
    return dict(psnr=p, ssim7=a, prod7=p * a, prodg=p * g, octets=b, taux=100 * b / 12288)


def canaux_actifs(net, imgs):
    try:
        med = net.entropy_bottleneck._get_medians().detach().reshape(1, -1, 1, 1)
    except Exception:
        med = 0.0
    pres = None
    with torch.no_grad():
        for im in imgs:
            y = net.g_a(torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0))
            sym = torch.round(y - med)
            p = (sym != 0).reshape(y.shape[1], -1).any(dim=1).float()
            pres = p if pres is None else pres + p
    n = len(imgs)
    return int((pres > 0).sum()), int((pres >= 0.01 * n).sum()), int((pres >= 0.1 * n).sum()), int(pres.numel())


def main():
    test, train = liste(os.path.join(RACINE, "test")), liste(os.path.join(RACINE, "train"))
    if not test or len(train) < N_CALIB:
        sys.exit("dataset introuvable ou train trop petit dans %s (monter D: : sudo mount -t drvfs D: /mnt/d)" % RACINE)
    imgs = [charge(f) for f in random.Random(1).sample(test, N)]
    calib = [charge(f) for f in random.Random(0).sample(train, N_CALIB)]
    toutes_test = [charge(f) for f in test]
    print("dataset :", RACINE, "| mesure : %d images de test | calibration : %d images de train | canaux actifs : %d images de test" % (
        len(imgs), len(calib), len(toutes_test)))
    print("seuils PSNR x SSIM : Or >30 | Legendaire >35 (niveau = pire des deux SSIM)\n")

    lignes = []
    for q in QS:
        t0 = time.time()
        net = zoo.bmshj2018_factorized(quality=q, pretrained=True).eval(); net.update(force=True)
        convs = [m for m in net.g_a.modules() if isinstance(m, nn.Conv2d)]
        for m in convs:
            m._w0 = m.weight.data.clone(); m._sa = None
            m.register_forward_pre_hook(fait_hook())
        act = canaux_actifs(net, toutes_test)
        print("qualite %d : canaux de sortie de g_a = %d | ACTIFS (au moins un symbole non nul) : %d | presents dans >= 1 %% des images : %d | dans >= 10 %% : %d" % (
            q, act[3], act[0], act[1], act[2]))
        stats = mesure_canaux(net, convs, calib)
        regle(convs, None)
        ref = evalue(net, imgs)

        def note(nom, r):
            lignes.append((q, nom, r["psnr"], r["ssim7"], r["prod7"], r["prodg"], r["prod7"] - ref["prod7"], r["octets"], r["taux"]))
            print("   %-46s PSNR %5.2f (%+.2f) | octets %6.1f (%.1f %%) | PSNRxSSIM 7x7 %5.2f (%+.2f) gauss %5.2f -> %s" % (
                nom, r["psnr"], r["psnr"] - ref["psnr"], r["octets"], r["taux"], r["prod7"], r["prod7"] - ref["prod7"], r["prodg"],
                niveau(min(r["prod7"], r["prodg"]))))

        note("float (reference)", ref)
        for nom, mode in (("int8 par canal, percentile 99,99 (equipe)", "p9999"), ("int8 par canal, percentile 99,999", "p99999"),
                          ("int8 par canal, maximum", "max")):
            regle(convs, mode, stats)
            note(nom, evalue(net, imgs))
        regle(convs, None)
        print("   (%.0f s)\n" % (time.time() - t0))

    print("| Qualite | Variante | PSNR (dB) | Octets | Taux | PSNR x SSIM (7x7) | PSNR x SSIM (gauss) | Perte vs float | Niveau |")
    print("|---|---|---|---|---|---|---|---|---|")
    for q, nom, p, s7, p7, pg, d, by, tx in lignes:
        print("| %d | %s | %.2f | %.1f | %.1f %% | %.2f | %.2f | %+.2f | %s |" % (q, nom, p, by, tx, p7, pg, d, niveau(min(p7, pg))))
    with open(CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qualite", "variante", "psnr", "ssim7", "psnr_x_ssim7", "psnr_x_ssim_gauss", "perte_vs_float", "octets", "taux_pct"])
        for q, nom, p, s7, p7, pg, d, by, tx in lignes:
            w.writerow([q, nom, "%.3f" % p, "%.4f" % s7, "%.3f" % p7, "%.3f" % pg, "%.3f" % d, "%.1f" % by, "%.2f" % tx])
    print("\nEcrit :", CSV)


if __name__ == "__main__":
    main()
