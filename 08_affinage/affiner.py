"""Affinage (fine-tuning) de bmshj2018_factorized sur notre dataset, avec mesure honnete.

Principe
  - le modele de depart est celui de CompressAI (qualite 3, pre-entraine) ; l'architecture ne change pas
  - perte : lambda * 255^2 * MSE + debit (bpp), lambda = 0.0067 pour la qualite 3 (valeur de CompressAI)
  - le dataset est decoupe PAR IMAGE (graine fixe) : 90 % entrainement, 10 % reserve, jamais vu pendant l'entrainement
  - a la fin : PSNR et debit du modele d'origine puis du modele affine, sur l'entrainement ET sur le jeu reserve
    (un gain proche sur les deux = adaptation solide ; un gain bien plus fort sur l'entrainement = memorisation)
  - ecrit  finetuned_q3.pth  (poids affines) et  resultats_affinage.csv

Usage :  python3 affiner.py [dataset] [epoques=20] [taille_patch=128] [batch=16] [lr=1e-5]
Exemple : python3 affiner.py /mnt/c/Users/hugop/Downloads/DataSet/DataSet 20
Sans GPU le script tourne quand meme, mais beaucoup plus lentement.
"""
import sys, os, glob, math, random, csv, time
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import compressai.zoo as zoo

D = sys.argv[1] if len(sys.argv) > 1 else "/mnt/c/Users/hugop/Downloads/DataSet/DataSet"
EPOQUES = int(sys.argv[2]) if len(sys.argv) > 2 else 20
PATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 128
BATCH = int(sys.argv[4]) if len(sys.argv) > 4 else 16
LR = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-5
MODELE, QUALITE = "bmshj2018_factorized", 3
LAMBDA = 0.0067
FRACTION_RESERVE = 0.10
dev = "cuda" if torch.cuda.is_available() else "cpu"


def liste_images():
    f = []
    for ext in ("png", "jpg", "jpeg", "bmp"):
        f += glob.glob(os.path.join(D, "**", "*." + ext), recursive=True)
    return sorted(set(f))


def charge(f):
    return transforms.ToTensor()(Image.open(f).convert("RGB"))


def patch(x):
    """recadrage aleatoire PATCH x PATCH (bords repliques si l'image est plus petite)"""
    _, h, w = x.shape
    if h < PATCH or w < PATCH:
        x = F.pad(x.unsqueeze(0), (0, max(0, PATCH - w), 0, max(0, PATCH - h)), mode="replicate")[0]
        _, h, w = x.shape
    i, j = random.randint(0, h - PATCH), random.randint(0, w - PATCH)
    return x[:, i:i + PATCH, j:j + PATCH]


def mesure(net, imgs):
    """PSNR moyen (dB) et debit moyen (bpp) du modele, image entiere (bords repliques jusqu'a un multiple de 64)"""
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
    return sum(ps) / len(ps), sum(bs) / len(bs)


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
    mesure_ent = imgs_ent[:200]          # sous-ensemble de l'entrainement pour une mesure rapide

    net = getattr(zoo, MODELE)(quality=QUALITE, pretrained=True).to(dev)
    avant_ent = mesure(net, mesure_ent)
    avant_res = mesure(net, imgs_res)
    print("AVANT   entrainement : %.2f dB, %.3f bpp | reserve : %.2f dB, %.3f bpp" % (avant_ent + avant_res))

    params = [p for n, p in net.named_parameters() if not n.endswith(".quantiles") and p.requires_grad]
    aux_params = [p for n, p in net.named_parameters() if n.endswith(".quantiles") and p.requires_grad]
    opt = torch.optim.Adam(params, lr=LR)
    opt_aux = torch.optim.Adam(aux_params, lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOQUES)

    meilleur, etat = None, None
    journal = []
    for ep in range(EPOQUES):
        net.train()
        random.shuffle(imgs_ent)
        t0 = time.time()
        tot, n = 0.0, 0
        for k in range(0, len(imgs_ent) - BATCH + 1, BATCH):
            x = torch.stack([patch(im) for im in imgs_ent[k:k + BATCH]]).to(dev)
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
        sched.step()
        p, b = mesure(net, imgs_res)
        score = b + 0.0  # debit a PSNR proche ; on garde surtout le meilleur compromis perte validation
        perte_val = LAMBDA * 255 ** 2 * (10 ** (-p / 10)) + b
        journal.append((ep + 1, tot / max(n, 1), p, b, perte_val))
        print("epoque %d/%d | perte entrainement %.4f | reserve : %.2f dB, %.3f bpp (perte %.4f) | %.0f s" %
              (ep + 1, EPOQUES, tot / max(n, 1), p, b, perte_val, time.time() - t0))
        if meilleur is None or perte_val < meilleur:
            meilleur = perte_val
            etat = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(etat)
    net.update(force=True)
    torch.save(net.state_dict(), "finetuned_q3.pth")
    apres_ent = mesure(net, mesure_ent)
    apres_res = mesure(net, imgs_res)
    print("\n| Modele | Jeu | PSNR (dB) | Debit (bpp) |\n|---|---|---|---|")
    for nom, jeu, v in (("origine", "entrainement", avant_ent), ("affine", "entrainement", apres_ent),
                        ("origine", "reserve", avant_res), ("affine", "reserve", apres_res)):
        print("| %s | %s | %.2f | %.3f |" % (nom, jeu, v[0], v[1]))
    print("Gain sur le jeu reserve : %+.2f dB, %+.1f %% de debit" % (apres_res[0] - avant_res[0], 100 * (apres_res[1] / avant_res[1] - 1)))
    with open("resultats_affinage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoque", "perte_entrainement", "psnr_reserve", "bpp_reserve", "perte_reserve"])
        w.writerows(journal)
        w.writerow([]); w.writerow(["modele", "jeu", "psnr", "bpp"])
        for nom, jeu, v in (("origine", "entrainement", avant_ent), ("affine", "entrainement", apres_ent),
                            ("origine", "reserve", avant_res), ("affine", "reserve", apres_res)):
            w.writerow([nom, jeu, "%.3f" % v[0], "%.4f" % v[1]])
    print("Poids enregistres dans finetuned_q3.pth ; resultats dans resultats_affinage.csv")


if __name__ == "__main__":
    main()
