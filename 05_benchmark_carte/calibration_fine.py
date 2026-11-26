"""Calibration fine des echelles d'entree int8 de l'encodeur g_a (qualites 7 et 8), SANS entrainement.

Suite de diagnostic_int8.py : le maximum (au lieu du percentile 99,99) recuperait environ 1 point de PSNR x SSIM, mais la
qualite 8 restait a 34,6 (seuil Legendaire 35). On teste ici une calibration plus soignee, toujours en PTQ :
  v1  maximum moyen sur 20 images           (= meilleur resultat precedent, reference)
  v2  maximum moyen sur 100 images de calibration
  v3  maximum GLOBAL sur 100 images          (l'echelle couvre toutes les valeurs vues)
  v4  v3 avec l'echelle de la couche 1 fixee a 1,0 (l'entree est l'image, comprise entre 0 et 1)
  v5  v4 puis recherche par couche d'un facteur de reduction de l'echelle (1 ; 0,9 ; 0,8 ; ... 0,5) :
      reduire l'echelle ecrete quelques valeurs rares mais affine la resolution des autres. Les facteurs sont choisis
      sur 50 images de train differentes de la calibration (jamais sur les images de mesure).
Poids int8 (une echelle par canal de sortie), entrees int8 (une echelle par couche), decodeur g_s flottant.
Mesure sur N images de test (Random(1).sample) : les valeurs flottantes different un peu des tableaux a 50 images.
Les echelles retenues sont ecrites dans echelles_q<q>.json (pour l'export / l'equipe).

Usage (venv-cai actif, dans 05_benchmark_carte) :
    python3 calibration_fine.py [N=200] [qualites=7,8] [racine_dataset]
Sorties : tableaux a l'ecran, calibration_fine.csv, echelles_q7.json, echelles_q8.json"""
import sys, os, glob, random, math, csv, time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
import compressai.zoo as zoo

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
QS = [int(q) for q in (sys.argv[2] if len(sys.argv) > 2 else "7,8").split(",")]
RACINE = sys.argv[3] if len(sys.argv) > 3 else "/mnt/d/deepgreen/Dataset"
N_CALIB = 100
N_SELECT = 50
FACTEURS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
CSV = "calibration_fine.csv"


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


def fait_hook():
    def hook(mod, inp):
        x = inp[0]
        if ETAT["calib"]:
            mod._cal.append(x.detach().abs().max().item())      # maximum de cette image pour cette couche
            return None
        if mod._qmax:
            s = mod._amax / mod._qmax
            return (torch.clamp(torch.round(x / s), -mod._qmax, mod._qmax) * s,)
        return None
    return hook


def poids_q(m):
    w = m._w0
    s = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12) / 127
    return torch.clamp(torch.round(w / s), -127, 127) * s


def regle(convs, int8, amax):
    for m, a in zip(convs, amax):
        m.weight.data.copy_(poids_q(m) if int8 else m._w0)
        m._qmax = 127 if int8 else 0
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
    if not test or len(train) < N_CALIB + N_SELECT:
        sys.exit("dataset introuvable ou train trop petit dans %s (monter D: : sudo mount -t drvfs D: /mnt/d)" % RACINE)
    imgs = [charge(f) for f in random.Random(1).sample(test, N)]
    tr = random.Random(0).sample(train, N_CALIB + N_SELECT)
    calib = [charge(f) for f in tr[:N_CALIB]]
    select = [charge(f) for f in tr[N_CALIB:]]
    print("dataset :", RACINE, "| mesure : %d images de test | calibration : %d | choix des facteurs : %d (train)" % (
        len(imgs), len(calib), len(select)))
    print("seuils PSNR x SSIM : Or >30 | Legendaire >35 (niveau = pire des deux SSIM)\n")

    lignes = []
    for q in QS:
        t0 = time.time()
        net = zoo.bmshj2018_factorized(quality=q, pretrained=True).eval(); net.update(force=True)
        convs = [m for m in net.g_a.modules() if isinstance(m, nn.Conv2d)]
        for m in convs:
            m._w0 = m.weight.data.clone(); m._cal = []; m._qmax = 0; m._amax = 1.0
            m.register_forward_pre_hook(fait_hook())
        nc = len(convs)
        regle(convs, False, [1.0] * nc)
        ETAT["calib"] = True
        with torch.no_grad():
            for im in calib:
                net(torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0))
        ETAT["calib"] = False
        cal = np.array([m._cal for m in convs])                 # (couches, images)
        v1 = [max(float(c[:20].mean()), 1e-8) for c in cal]
        v2 = [max(float(c.mean()), 1e-8) for c in cal]
        v3 = [max(float(c.max()), 1e-8) for c in cal]
        v4 = list(v3); v4[0] = 1.0
        print("qualite %d : echelles d'entree par couche" % q)
        for nom, v in (("v1 max moyen (20 img)", v1), ("v2 max moyen (100 img)", v2), ("v3 max global", v3), ("v4 couche 1 = 1,0", v4)):
            print("   %-24s %s" % (nom, " | ".join("%.3f" % a for a in v)))

        regle(convs, False, v3)
        ref = evalue(net, imgs)

        def note(nom, r):
            lignes.append((q, nom, r["psnr"], r["ssim7"], r["prod7"], r["prodg"], r["prod7"] - ref["prod7"]))
            print("   %-52s PSNR %5.2f | PSNRxSSIM 7x7 %5.2f (%+.2f) gauss %5.2f -> %s" % (
                nom, r["psnr"], r["prod7"], r["prod7"] - ref["prod7"], r["prodg"], niveau(min(r["prod7"], r["prodg"]))))

        note("float (reference)", ref)
        for nom, v in (("v1 max moyen sur 20 images", v1), ("v2 max moyen sur 100 images", v2),
                       ("v3 max global sur 100 images", v3), ("v4 = v3 avec couche 1 a 1,0", v4)):
            regle(convs, True, v)
            note(nom, evalue(net, imgs))

        # v5 : facteur par couche, choisi sur les images "select" (descente par coordonnees, 2 passes)
        best = list(v4)
        regle(convs, True, best)
        score = evalue(net, select)["prod7"]
        fac = [1.0] * nc
        for passe in range(2):
            for k in range(nc):
                for f in FACTEURS:
                    essai = list(best); essai[k] = v4[k] * f
                    regle(convs, True, essai)
                    s = evalue(net, select)["prod7"]
                    if s > score + 1e-9:
                        score, best, fac[k] = s, essai, f
        print("   facteurs retenus par couche (choisis sur train) : %s | echelles : %s" % (
            fac, " | ".join("%.3f" % a for a in best)))
        regle(convs, True, best)
        note("v5 = v4 + facteur par couche (choisi sur train)", evalue(net, imgs))
        with open("echelles_q%d.json" % q, "w") as f:
            import json
            json.dump({"qualite": q, "convolutions_g_a": nc, "echelle_entree_amax": best, "qmax": 127,
                       "poids": "int8, une echelle par canal de sortie", "facteurs_vs_max_global": fac}, f, indent=1)
        regle(convs, False, [1.0] * nc)
        print("   (%.0f s)\n" % (time.time() - t0))

    print("| Qualite | Calibration | PSNR (dB) | PSNR x SSIM (7x7) | PSNR x SSIM (gauss) | Perte vs float | Niveau |")
    print("|---|---|---|---|---|---|---|")
    for q, nom, p, s7, p7, pg, d in lignes:
        print("| %d | %s | %.2f | %.2f | %.2f | %+.2f | %s |" % (q, nom, p, p7, pg, d, niveau(min(p7, pg))))
    with open(CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qualite", "calibration", "psnr", "ssim7", "psnr_x_ssim7", "psnr_x_ssim_gauss", "perte_vs_float"])
        for q, nom, p, s7, p7, pg, d in lignes:
            w.writerow([q, nom, "%.3f" % p, "%.4f" % s7, "%.3f" % p7, "%.3f" % pg, "%.3f" % d])
    print("\nEcrit :", CSV, "et echelles_q<qualite>.json")


if __name__ == "__main__":
    main()
