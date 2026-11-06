"""Entrainement conscient de la quantification int8 (QAT) de bmshj2018_factorized sur notre dataset.

Pourquoi : la chaine cible (Acetone / LoCoD, CPU et FPGA) calcule les convolutions en entiers 8 bits. Sans precaution,
l'int8 coute environ 1,4 dB (voir 01_compressai/quantif_int8.py). Ici on re-entraine le modele EN SIMULANT l'int8
dans le calcul, pour que les poids s'adaptent a l'arrondi et que cette perte diminue.

Ce qui est quantifie (comme dans quantif_int8.py et sur la carte) : poids et entrees des 8 convolutions
(g_a et g_s) ; GDN, biais et modele d'entropie restent en flottant.
  poids   : 8 bits symetriques, une echelle par canal de sortie (recalculee a chaque pas)
  entrees : 8 bits symetriques, une echelle par couche, mesuree sur des images de calibration
            (percentile 99,99 %) puis FIXE pendant l'entrainement, comme sur la carte
Gradient : "straight-through" (l'arrondi est ignore dans la retropropagation).

Meme protocole honnete que affiner.py : decoupe PAR IMAGE (graine 0), 90 % entrainement / 10 % reserve jamais vu.
A la fin le script garde les echelles d'entrainement (les recalibrer fait perdre ~1,4 dB) et compare sur le jeu reserve :
  flottant d'origine | int8 sans entrainement (PTQ) | int8 apres QAT | flottant avec les poids QAT

Sorties : qat_q3.pth (poids flottants adaptes), qat_q3_int8.npz (poids int8 + echelles, pour l'export),
          qat_echelles.json (echelles des entrees), resultats_qat.csv

Usage :  python3 affiner_qat.py [dataset] [epoques=10] [taille_patch=64] [batch=32] [lr=2e-6] [poids_depart.pth]
Exemple : python3 affiner_qat.py /mnt/c/Users/hugop/Downloads/DataSet/DataSet 10
          python3 affiner_qat.py /mnt/c/Users/hugop/Downloads/DataSet/DataSet 10 64 32 2e-6 finetuned_q3.pth
Attention : de nouveaux poids imposent de refaire l'export Aidge/Acetone et de regenerer locod-cpu et le bitstream."""
import sys, os, glob, math, random, csv, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import compressai.zoo as zoo

D = sys.argv[1] if len(sys.argv) > 1 else "/mnt/c/Users/hugop/Downloads/DataSet/DataSet"
EPOQUES = int(sys.argv[2]) if len(sys.argv) > 2 else 10
PATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 64
BATCH = int(sys.argv[4]) if len(sys.argv) > 4 else 32
LR = float(sys.argv[5]) if len(sys.argv) > 5 else 2e-6
DEPART = sys.argv[6] if len(sys.argv) > 6 else None
MODELE, QUALITE = "bmshj2018_factorized", 3
LAMBDA = 0.0067
FRACTION_RESERVE = 0.10
N_CALIB = 40
QMAX = 127
dev = "cuda" if torch.cuda.is_available() else "cpu"
ETAT = {"actif": False, "calib": False}


# ---------------------------------------------------------------- donnees (identique a affiner.py)
def liste_images():
    f = []
    for ext in ("png", "jpg", "jpeg", "bmp"):
        f += glob.glob(os.path.join(D, "**", "*." + ext), recursive=True)
    return sorted(set(f))


def charge(f):
    return transforms.ToTensor()(Image.open(f).convert("RGB"))


def patch(x):
    _, h, w = x.shape
    if h < PATCH or w < PATCH:
        x = F.pad(x.unsqueeze(0), (0, max(0, PATCH - w), 0, max(0, PATCH - h)), mode="replicate")[0]
        _, h, w = x.shape
    i, j = random.randint(0, h - PATCH), random.randint(0, w - PATCH)
    return x[:, i:i + PATCH, j:j + PATCH]


# ---------------------------------------------------------------- fausse quantification int8
def fq_entrees(x, amax):
    """int8 simule ; le gradient est NUL pour les valeurs saturees (hors de +-amax), sinon il passe tel quel"""
    s = amax / QMAX
    xc = torch.clamp(x / s, -QMAX, QMAX)
    return (xc + (torch.round(xc) - xc).detach()) * s


def echelle_poids(w, transposee):
    # une echelle par canal de sortie : dim 0 pour Conv2d, dim 1 pour ConvTranspose2d
    dims = (0, 2, 3) if transposee else (1, 2, 3)
    return w.abs().amax(dim=dims, keepdim=True).clamp_min(1e-12) / QMAX


def fq_poids(w, transposee):
    s = echelle_poids(w.detach(), transposee)       # l'echelle n'a pas de gradient
    wc = w / s
    return (wc + (torch.round(wc) - wc).detach()) * s


def installe(net):
    """remplace le calcul des 8 convolutions par une version qui simule l'int8 quand ETAT['actif'] est vrai"""
    convs = [m for sub in (net.g_a, net.g_s) for m in sub.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    for m in convs:
        m._amax = 1.0
        m._cal = []
        m._orig = m.forward

        def f(x, m=m):
            if ETAT["calib"]:
                v = x.detach().abs().flatten()
                if v.numel() > 1000000:
                    v = v[:: v.numel() // 1000000 + 1]
                m._cal.append(torch.quantile(v.float(), 0.9999).item())
                return m._orig(x)
            if not ETAT["actif"]:
                return m._orig(x)
            xq = fq_entrees(x, m._amax)
            if isinstance(m, nn.ConvTranspose2d):
                w = fq_poids(m.weight, True)
                return F.conv_transpose2d(xq, w, m.bias, m.stride, m.padding, m.output_padding, m.groups, m.dilation)
            w = fq_poids(m.weight, False)
            return F.conv2d(xq, w, m.bias, m.stride, m.padding, m.dilation, m.groups)
        m.forward = f
    return convs


def calibre(net, convs, imgs):
    """fixe l'echelle des entrees de chaque convolution (poids et entrees flottants)"""
    net.eval()
    for m in convs:
        m._cal = []
    ETAT["calib"] = True
    with torch.no_grad():
        for x in imgs:
            x = x.unsqueeze(0).to(dev)
            h, w = x.shape[2:]
            H, W = (h + 63) // 64 * 64, (w + 63) // 64 * 64
            net(F.pad(x, (0, W - w, 0, H - h), mode="replicate"))
    ETAT["calib"] = False
    for m in convs:
        m._amax = max(sum(m._cal) / len(m._cal), 1e-8)


# ---------------------------------------------------------------- mesure
def mesure(net, imgs, actif):
    ETAT["actif"] = actif
    net.eval()
    ps, bs = [], []
    with torch.no_grad():
        for x in imgs:
            x = x.unsqueeze(0).to(dev)
            h, w = x.shape[2:]
            H, W = (h + 63) // 64 * 64, (w + 63) // 64 * 64
            out = net(F.pad(x, (0, W - w, 0, H - h), mode="replicate"))
            xh = out["x_hat"].clamp(0, 1)[:, :, :h, :w]
            mse = torch.mean((xh - x) ** 2).item()
            ps.append(99.0 if mse == 0 else 10 * math.log10(1.0 / mse))
            bs.append(sum(-torch.log2(l).sum() for l in out["likelihoods"].values()).item() / (h * w))
    ETAT["actif"] = False
    return sum(ps) / len(ps), sum(bs) / len(bs)


def charge_poids(net, chemin):
    sd = torch.load(chemin, map_location="cpu")
    for k, v in sd.items():       # les tables du codeur entropique changent de taille apres un affinage
        if k.endswith(("_quantized_cdf", "_offset", "_cdf_length")):
            parent, nom = k.rsplit(".", 1)
            setattr(net.get_submodule(parent), nom, v)
    net.load_state_dict(sd)


def main():
    fichiers = liste_images()
    assert len(fichiers) >= 10, "pas assez d'images trouvees dans " + D
    rng = random.Random(0)
    rng.shuffle(fichiers)
    n_res = max(1, int(len(fichiers) * FRACTION_RESERVE))
    reserve, entrain = fichiers[:n_res], fichiers[n_res:]
    print("%d images : %d entrainement, %d reservees | appareil : %s" % (len(fichiers), len(entrain), len(reserve), dev))
    imgs_ent = [charge(f) for f in entrain]
    imgs_res = [charge(f) for f in reserve]
    imgs_calib = imgs_ent[:N_CALIB]

    net = getattr(zoo, MODELE)(quality=QUALITE, pretrained=True)
    # reference : modele d'origine de CompressAI (meme si on part de poids affines)
    net.to(dev)
    convs = installe(net)
    calibre(net, convs, imgs_calib)
    ref_flottant = mesure(net, imgs_res, False)
    ref_ptq = mesure(net, imgs_res, True)
    print("ORIGINE   flottant : %.2f dB, %.3f bpp | int8 sans entrainement : %.2f dB, %.3f bpp (%+.2f dB)" %
          (ref_flottant + ref_ptq + (ref_ptq[0] - ref_flottant[0],)))
    if DEPART:
        charge_poids(net, DEPART)
        net.to(dev)
        calibre(net, convs, imgs_calib)
        dep_ptq = mesure(net, imgs_res, True)
        print("DEPART (%s) en int8 sans entrainement : %.2f dB, %.3f bpp" % ((DEPART,) + dep_ptq))

    params = [p for n, p in net.named_parameters() if not n.endswith(".quantiles") and p.requires_grad]
    aux_params = [p for n, p in net.named_parameters() if n.endswith(".quantiles") and p.requires_grad]
    opt = torch.optim.Adam(params, lr=LR)
    opt_aux = torch.optim.Adam(aux_params, lr=1e-3)

    p0, b0 = mesure(net, imgs_res, True)
    meilleur = LAMBDA * 255 ** 2 * (10 ** (-p0 / 10)) + b0     # le point de depart compte : on ne fait jamais pire
    etat = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    journal, pas = [], 0
    print("DEPART int8 : %.2f dB, %.3f bpp (perte %.4f)" % (p0, b0, meilleur))
    for ep in range(EPOQUES):
        net.train()
        ETAT["actif"] = True
        random.shuffle(imgs_ent)
        t0 = time.time()
        tot, n = 0.0, 0
        for k in range(0, len(imgs_ent) - BATCH + 1, BATCH):
            x = torch.stack([patch(im) for im in imgs_ent[k:k + BATCH]]).to(dev)
            pas += 1
            for g in opt.param_groups:               # echauffement : pas croissant pendant 100 pas
                g["lr"] = LR * 0.5 * (1 + math.cos(math.pi * ep / EPOQUES)) * min(1.0, pas / 100.0)
            opt.zero_grad(); opt_aux.zero_grad()
            out = net(x)
            npix = x.shape[0] * x.shape[2] * x.shape[3]
            bpp = sum(-torch.log2(l).sum() for l in out["likelihoods"].values()) / npix
            mse = F.mse_loss(out["x_hat"], x)
            perte = LAMBDA * 255 ** 2 * mse + bpp
            perte.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            aux = net.aux_loss()
            aux.backward()
            opt_aux.step()
            tot += perte.item(); n += 1
            if pas <= 5 or pas % 100 == 0:
                print("  pas %d : perte %.4f (debit %.3f bpp, eqm %.5f)" % (pas, perte.item(), bpp.item(), mse.item()))
        ETAT["actif"] = False
        p, b = mesure(net, imgs_res, True)
        perte_val = LAMBDA * 255 ** 2 * (10 ** (-p / 10)) + b
        journal.append((ep + 1, tot / max(n, 1), p, b, perte_val))
        print("epoque %d/%d | perte entrainement %.4f | reserve int8 : %.2f dB, %.3f bpp (perte %.4f) | %.0f s" %
              (ep + 1, EPOQUES, tot / max(n, 1), p, b, perte_val, time.time() - t0))
        if p < p0 - 3.0:
            print("ARRET : la qualite s'effondre (%.2f dB contre %.2f au depart). On garde les poids de depart." % (p, p0))
            break
        if perte_val < meilleur:
            meilleur = perte_val
            etat = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(etat)
    net.update(force=True)
    # PAS de recalibration ici : le modele s'est adapte aux echelles d'entrainement, ce sont elles qu'on exporte
    qat_int8 = mesure(net, imgs_res, True)
    qat_flot = mesure(net, imgs_res, False)

    lignes = [("flottant d'origine", ref_flottant), ("int8 sans entrainement (PTQ)", ref_ptq),
              ("int8 apres QAT", qat_int8), ("flottant avec poids QAT", qat_flot)]
    print("\nJeu reserve (%d images)\n| Modele | PSNR (dB) | Perte vs flottant | Debit (bpp) | Variation debit |\n|---|---|---|---|---|" % len(imgs_res))
    for nom, v in lignes:
        print("| %s | %.2f | %+.2f | %.3f | %+.1f %% |" % (nom, v[0], v[0] - ref_flottant[0], v[1], 100 * (v[1] / ref_flottant[1] - 1)))
    print("Perte int8 : %.2f dB sans entrainement -> %.2f dB apres QAT" %
          (ref_flottant[0] - ref_ptq[0], ref_flottant[0] - qat_int8[0]))

    torch.save(net.state_dict(), "qat_q3.pth")
    echelles, arrays = {}, {}
    for i, m in enumerate(convs):
        transp = isinstance(m, nn.ConvTranspose2d)
        s = echelle_poids(m.weight.detach(), transp)
        wq = torch.clamp(torch.round(m.weight.detach() / s), -QMAX, QMAX).to(torch.int8)
        nom = "conv%d" % i
        arrays[nom + "_w_int8"] = wq.cpu().numpy()
        arrays[nom + "_echelle_poids"] = s.flatten().cpu().numpy().astype(np.float32)
        arrays[nom + "_biais"] = m.bias.detach().cpu().numpy().astype(np.float32)
        arrays[nom + "_amax_entree"] = np.float32(m._amax)
        echelles[nom] = {"type": "ConvTranspose2d" if transp else "Conv2d", "amax_entree": m._amax,
                         "echelle_entree": m._amax / QMAX, "forme_poids": list(m.weight.shape)}
    np.savez("qat_q3_int8.npz", **arrays)
    with open("qat_echelles.json", "w") as f:
        json.dump(echelles, f, indent=1)
    with open("resultats_qat.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoque", "perte_entrainement", "psnr_reserve_int8", "bpp_reserve_int8", "perte_reserve"])
        w.writerows(journal)
        w.writerow([]); w.writerow(["modele", "psnr", "bpp"])
        for nom, v in lignes:
            w.writerow([nom, "%.3f" % v[0], "%.4f" % v[1]])
    print("Ecrit : qat_q3.pth, qat_q3_int8.npz (poids int8 + echelles), qat_echelles.json, resultats_qat.csv")


if __name__ == "__main__":
    main()
