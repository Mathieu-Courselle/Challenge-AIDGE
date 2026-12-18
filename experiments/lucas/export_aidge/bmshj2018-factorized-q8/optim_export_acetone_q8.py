"""Optimisation du codeur g_a de bmshj2018-factorized QUALITE 8 (ga_q8.onnx) dans Aidge, puis export C
avec Aidge Export Acetone (version q8 de ../bmshj2018-factorized/optim_export_acetone.py).

Lancement (Windows, depuis ce dossier) :
    ..\\..\\py_env_aidge\\Scripts\\python.exe optim_export_acetone_q8.py
Avant : export_balle_q8.py [--ckpt affine_q8.pth.tar] (ga_q8.onnx) et etude_canaux_actifs.py (meme modele).

Optimisations appliquees dans Aidge (toutes sans perte sur les symboles transmis) :
  1. Elagage des canaux latents morts de la derniere convolution (conv6). La liste vient de l'etude
     par les donnees (canaux_morts_compressai_q8.json : symbole round(y - mediane) toujours nul sur
     les 9 632 images d'apprentissage) ; modele d'origine : 45 morts, 275 actifs. En q8 les poids ne
     suffisent pas a les reperer de facon sure (somme |w| des morts jusqu'a 1,14, contre 0,08 en q3).
     Le sol remet la mediane dans les canaux morts (canaux_latents.json).
  2. Nettoyage du graphe (Identity, constantes figees, repliement des constantes).
  3. Pad + Conv fusionnes dans le meta-operateur PaddedConv2D (un seul noyau C).
  4. Memoire : placement optimise des tenseurs intermediaires (reutilisation des
     tampons) au lieu d'un tampon par tenseur.
  5. GDN : coefficients gamma <= 1e-6 mis a zero (70 % des gamma). Verifie avec
     CompressAI sur les 1 248 images de test : 1 symbole different sur 3,8 millions
     (niveau du bruit d'arrondi).
  6. GDN fusionne en un meta-operateur (Mul -> Conv2D 1x1 -> Sqrt -> Div) : un seul
     passage par blocs de pixels, plus de tampons intermediaires x^2 et beta+gamma*x^2.
  7. Noyaux C (noyaux_acetone/noyaux_ga.h) a la place des gabarits d'Acetone :
     NEON explicite pour le Cortex-A9, 2 fils (pthreads), gamma creux, resultat
     identique bit a bit a Aidge. Option --noyau-acetone : gabarits d'origine, sans
     fusion du GDN (pour comparer).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import aidge_core as aic
import aidge_onnx as aix
import aidge_backend_cpu  # noqa: F401  (backend "cpu" pour la verification)
import aidge_export_acetone as ace
from aidge_export_acetone import ExportLibAcetone
from aidge_export_acetone import operators as ace_ops
from aidge_export_acetone.export_registry import ExportNodeAcetone

ICI = Path(__file__).resolve().parent
QUALITE = 8
NOM = sys.argv[sys.argv.index("--nom") + 1] if "--nom" in sys.argv else "q8"   # q8n128 : codeur elague
ONNX = ICI / f"ga_{NOM}.onnx"
SORTIE = ICI / f"export_ga_acetone_optim_{NOM}"
# NB : PaddedConv2D est garde tel quel. Deplier en Pad + Conv2D (aic.expand_metaops)
# a ete essaye : le gabarit Pad d'Acetone 0.4 applique les marges aux axes N et C
# en 4D (sortie fausse, ecart ~11) et le gain de temps etait negligeable.
if "--sortie" in sys.argv:
    SORTIE = Path(sys.argv[sys.argv.index("--sortie") + 1]).resolve()
NOYAU_RAPIDE = "--noyau-acetone" not in sys.argv   # --noyau-acetone : gabarit Conv d'origine
SEUIL_GAMMA = 1e-6        # coefficients gamma du GDN mis a zero en dessous (--seuil-gamma X : autre
                          # valeur, la meme que celle de l'entrainement affiner_q8.py --seuil-gamma X)
if "--seuil-gamma" in sys.argv:
    SEUIL_GAMMA = float(sys.argv[sys.argv.index("--seuil-gamma") + 1])
NOYAUX = ICI / "noyaux_acetone"
DIMS_ENTREE = [1, 3, 64, 64]

# Canaux morts et medianes du modele d'entropie : etude par les donnees (etude_canaux_actifs.py)
ETUDE = ICI / f"canaux_morts_compressai_{NOM}.json"


def memoire_optimisee(scheduler, **kwargs):
    """generate_optimized_memory_info d'Aidge 0.10 renvoie des OCTETS, mais
    scheduler_export d'Acetone 0.4 remultiplie pic et decalages par la taille du
    type (4 octets en float32) : 4 fois trop de memoire. On divise ici par 4
    pour que le resultat final soit juste."""
    pic, infos = aic.mem_info.generate_optimized_memory_info(scheduler, **kwargs)
    pic = max(pic) if isinstance(pic, list) else pic
    for k in infos:
        for i in range(len(infos[k])):
            assert infos[k][i]["offset"] % 4 == 0
            infos[k][i]["offset"] //= 4
    return -(-pic // 4), infos


def charger():
    model = aix.load_onnx(str(ONNX))
    aic.remove_identity(model)
    return model


def noeud(model, nom):
    return next(n for n in model.get_nodes() if n.name() == nom)


def elaguer_conv6(model):
    """Garde seulement les canaux de sortie actifs de la derniere convolution."""
    conv = noeud(model, "data_6_Conv")
    w_prod, b_prod = conv.get_parent(1), conv.get_parent(2)
    w = np.array(w_prod.get_operator().get_output(0))
    b = np.array(b_prod.get_operator().get_output(0))
    e = json.load(open(ETUDE))
    actifs, morts = np.array(e["alive"]), np.array(e["dead"])
    assert len(actifs) + len(morts) == w.shape[0]
    w_prod.get_operator().set_output(0, aic.Tensor(np.ascontiguousarray(w[actifs])))
    b_prod.get_operator().set_output(0, aic.Tensor(np.ascontiguousarray(b[actifs])))
    # Le Conv2D interne du meta-operateur connait son nombre de canaux de sortie
    for n in conv.get_operator().get_micro_graph().get_nodes():
        if n.type() == "Conv2D" and hasattr(n.get_operator().attr, "out_channels"):
            n.get_operator().attr.out_channels = len(actifs)
    return actifs, morts, w.shape[0]


def elaguer_gamma(model):
    """Met a zero les coefficients gamma du GDN <= SEUIL_GAMMA. Renvoie (gardes, total)."""
    gardes = total = 0
    for k in (1, 3, 5):
        prod = noeud(model, f"data_{k}_gamma")
        g = np.array(prod.get_operator().get_output(0)).copy()
        g[g <= SEUIL_GAMMA] = 0
        prod.get_operator().set_output(0, aic.Tensor(np.ascontiguousarray(g)))
        gardes += int((g != 0).sum()); total += g.size
    return gardes, total


def fusionner_gdn(model):
    """Mul -> Conv2D 1x1 -> Sqrt -> Div  =>  un meta-operateur GDN."""
    n = aic.fuse_to_metaops(model, "Mul->Conv2D->Sqrt-0-1>Div", "GDN")
    for nd in model.get_nodes():                     # noms requis par l'export
        if nd.type() == "GDN" and nd.name() == "":
            nd.set_name(nd.get_parent(2).name().replace("_gamma", "_GDN"))
    return n


def optimiser(model, fusion=None):
    fusion = NOYAU_RAPIDE if fusion is None else fusion
    actifs, morts, nb_total = elaguer_conv6(model)
    gardes, total = elaguer_gamma(model)
    model.forward_dims(dims=[DIMS_ENTREE], allow_data_dependency=True)
    aic.set_producers_constant(model) if hasattr(aic, "set_producers_constant") else None
    aic.constant_folding(model)
    if fusion:
        fusionner_gdn(model)
    model.forward_dims(dims=[DIMS_ENTREE], allow_data_dependency=True)
    optimiser.gamma = (gardes, total)
    return actifs, morts, nb_total


@ExportLibAcetone.register_metaop("GDN", "Mul->Conv2D->Sqrt-0-1>Div",
                                  aic.ImplSpec(aic.IOSpec(aic.dtype.float32)))
class GDNAcetone(ExportNodeAcetone):
    """Export du meta-operateur GDN : noyau gdn_f32 de noyaux_ga.h, gamma au format CSR."""
    forward_template = NOYAUX / "gdn.jinja"
    include_list = ["noyaux_ga.h"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        g = np.array(self.node.get_parent(2).get_operator().get_output(0)).reshape(
            self.node.get_parent(3).get_operator().get_output(0).dims[0], -1)
        row, col, val = [0], [], []
        for c in range(g.shape[0]):
            nz = np.nonzero(g[c])[0]
            col += [int(i) for i in nz]
            val += [float(np.float32(g[c, i])).hex() + "f" for i in nz]
            row.append(len(col))
        self.attributes["gdn_row"], self.attributes["gdn_col"], self.attributes["gdn_val"] = row, col, val
        self.register_tensors({
            "X": self.get_tensor_fragment(0, is_input=True),   # x (entree du Mul)
            "B": self.get_tensor_fragment(3, is_input=True),   # beta
            "Y": self.get_tensor_fragment(0, is_input=False),
        })


def executer_cpu(model, x):
    model.set_backend("cpu")
    model.set_datatype(aic.dtype.float32)
    model.forward_dims(dims=[list(x.shape)], allow_data_dependency=True)
    s = aic.SequentialScheduler(model)
    s.generate_scheduling()
    s.forward(data=[aic.Tensor(x)])
    out = list(model.get_output_nodes())[0]
    return np.array(out.get_operator().get_output(0)).copy()


def stats(model, titre):
    types = {}
    for n in model.get_nodes():
        types[n.type()] = types.get(n.type(), 0) + 1
    nb_param = 0
    for n in model.get_nodes():
        if n.type() == "Producer":
            nb_param += np.array(n.get_operator().get_output(0)).size
    print(f"{titre} : {sum(v for k, v in types.items() if k != 'Producer')} noeuds de calcul,"
          f" {nb_param} parametres ({nb_param * 4 / 1e6:.2f} Mo en float32) ; {types}")
    return nb_param


def main():
    # ---- 1. Modele d'origine (reference) -----------------------------------
    ref = charger()
    print("Couverture native Aidge :", aix.has_native_coverage(ref))
    p0 = stats(ref, "Origine")

    # ---- 2. Modele optimise -------------------------------------------------
    opt = charger()
    actifs, morts, nb_total = optimiser(opt)
    p1 = stats(opt, "Optimise")
    print(f"Canaux latents : {len(actifs)} actifs / {len(morts)} morts sur {nb_total}")

    # ---- 3. Verification numerique (backend cpu d'Aidge) --------------------
    rng = np.random.default_rng(0)
    entrees = [np.load(ICI / "entree_ref.npy").astype(np.float32).reshape(DIMS_ENTREE)]
    entrees += [rng.random(DIMS_ENTREE, dtype=np.float32) for _ in range(4)]
    ecart = 0.0
    for x in entrees:
        y_ref = executer_cpu(ref, x)
        y_opt = executer_cpu(opt, x)
        ecart = max(ecart, float(np.abs(y_ref[:, actifs] - y_opt).max()))
    g, t = optimiser.gamma
    print(f"Gamma du GDN gardes : {g} / {t} ({100 * g / t:.1f} %)")
    print(f"Ecart max origine/optimise sur les canaux actifs : {ecart:.2e}"
          " (vient de la mise a zero des petits gamma ; symboles : voir etude_gamma.py)")
    assert ecart < 1e-2, "le modele optimise s'ecarte trop de l'origine"

    # ---- 4. Export Acetone ---------------------------------------------------
    # 5e optimisation : noyau de convolution rapide (noyaux_acetone/conv2d_rapide.jinja)
    # a la place du gabarit d'Acetone, pour les Conv 5x5 (PaddedConv2D) et 1x1 (GDN).
    if NOYAU_RAPIDE:
        for cls in (ace_ops.PaddedConv2d, ace_ops.Conv2d):
            cls.forward_template = NOYAUX / "conv2d_rapide.jinja"
            cls.include_list = ["stddef.h", "noyaux_ga.h"]
    exp = charger()
    optimiser(exp)
    exp.set_backend(ExportLibAcetone._name)
    exp.set_datatype(aic.dtype.float32)
    ExportLibAcetone.check_coverage(exp)
    ExportLibAcetone.check_implementation_coverage(exp)
    exp.forward_dims(dims=[DIMS_ENTREE], allow_data_dependency=True)
    sched = aic.SequentialScheduler(exp)
    sched.generate_scheduling()

    shutil.rmtree(SORTIE, ignore_errors=True)
    SORTIE.mkdir(parents=True, exist_ok=True)
    sans_reutil = sum(np.array(n.get_operator().get_output(0)).size * 4
                      for n in exp.get_nodes() if n.type() != "Producer")
    ace.export.scheduler_export(
        sched, str(SORTIE), ExportLibAcetone,
        memory_manager=memoire_optimisee,
        memory_manager_args={"stats_folder": str(SORTIE / "stats"),
                             "wrapping": False, "multiple_mems": False},
    )
    if NOYAU_RAPIDE:
        shutil.copy(NOYAUX / "noyaux_ga.h", SORTIE / "dnn" / "src" / "noyaux_ga.h")
        shutil.copy(NOYAUX / "README_export.md", SORTIE / "README.md")
    pic_opt, _ = memoire_optimisee(sched, stats_folder=None, wrapping=False, multiple_mems=False)
    print(f"Memoire de travail : {sans_reutil / 1e3:.0f} ko (un tampon par tenseur)"
          f" -> {pic_opt * 4 / 1e3:.0f} ko (tampons reutilises)")

    ace.export.generate_libdnn(export_folder=str(SORTIE), outputs_name=["latents"],
                               outputs_dtype=["float"], inputs_name=["image"], inputs_dtype=["float"])

    # Correspondance des canaux pour le sol (et les medianes si l'etude existe)
    info = {"qualite": QUALITE, "nb_canaux_total": int(nb_total), "canaux_actifs": actifs.tolist(),
            "canaux_morts": morts.tolist(),
            "regle": "sortie[k] = canal actifs[k] de y ; pour chaque canal mort, y_hat = mediane (symbole 0)"}
    if ETUDE.exists():
        e = json.load(open(ETUDE))
        assert e["dead"] == morts.tolist(), "l'etude CompressAI ne porte pas sur les memes canaux"
        info["medianes_canaux_morts"] = [e["medians"][c] for c in morts]
    json.dump(info, open(SORTIE / "canaux_latents.json", "w"), indent=1)

    # Fichiers de reference (float32 bruts, ordre NCHW) et programme de test
    y_ref = executer_cpu(charger_opt_cpu(), entrees[0])
    (SORTIE / "data").mkdir(exist_ok=True)
    entrees[0].astype(np.float32).tofile(SORTIE / "data" / "entree_ref.bin")
    y_ref.astype(np.float32).tofile(SORTIE / "data" / "sortie_ref.bin")
    ecrire_main(SORTIE, int(np.prod(DIMS_ENTREE)), int(y_ref.size), actifs, morts, nb_total)
    print(f"Parametres : {p0} -> {p1} ({100 * (1 - p1 / p0):.1f} % en moins)")
    print("Export ecrit dans", SORTIE)


MAIN_C = r"""/* Programme de test du codeur g_a optimise (genere par optim_export_acetone.py).
 *   gcc -O3 -pthread -I dnn -I dnn/include main.c dnn/src/forward.c -lm -o bin/run_export
 *   ./bin/run_export                         compare a data/sortie_ref.bin
 *   ./bin/run_export entree.bin sortie.bin   entree : %(n_in)d float32 (1x3x64x64, NCHW, [0,1])
 *                                            sortie : %(n_out)d float32 (1x%(c)dx4x4, canaux actifs)
 *   ./bin/run_export --bench N               temps moyen sur N inferences
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "forward.h"

#define N_IN  %(n_in)d
#define N_OUT %(n_out)d

/* Canaux de y (192) calcules par le reseau, dans l'ordre de la sortie. */
static const int canaux_actifs[%(c)d] = {%(actifs)s};

/* Remet les latents dans le format d'origine 1x%(nb)dx4x4 : pour les canaux
 * morts, on ecrit la mediane du modele d'entropie (symbole 0). */
void latents_vers_%(nb)d(const float *actifs, const float *medianes_%(nb)d, float *y_%(nb)d)
{
    for (int c = 0; c < %(nb)d; ++c)
        for (int p = 0; p < 16; ++p) y_%(nb)d[c * 16 + p] = medianes_%(nb)d[c];
    for (int k = 0; k < %(c)d; ++k)
        memcpy(&y_%(nb)d[canaux_actifs[k] * 16], &actifs[k * 16], 16 * sizeof(float));
}

static int lire(const char *f, float *v, size_t n)
{
    FILE *fp = fopen(f, "rb");
    if (!fp || fread(v, sizeof(float), n, fp) != n) { fprintf(stderr, "lecture %%s impossible\n", f); return 1; }
    fclose(fp); return 0;
}

static double maintenant(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv)
{
    static float x[N_IN], ref[N_OUT];
    float *y = NULL;
    if (argc == 3 && strcmp(argv[1], "--bench") != 0) {
        if (lire(argv[1], x, N_IN)) return 1;
        model_forward(x, &y);
        FILE *fp = fopen(argv[2], "wb");
        if (!fp) return 1;
        fwrite(y, sizeof(float), N_OUT, fp); fclose(fp);
        return 0;
    }
    if (lire("data/entree_ref.bin", x, N_IN) || lire("data/sortie_ref.bin", ref, N_OUT)) return 1;
    int n = (argc == 3) ? atoi(argv[2]) : 1;
    double t0 = maintenant();
    for (int i = 0; i < n; ++i) model_forward(x, &y);
    double dt = (maintenant() - t0) / n;
    float e = 0;
    for (int i = 0; i < N_OUT; ++i) e = fmaxf(e, fabsf(y[i] - ref[i]));
    printf("ecart max avec Aidge : %%.3e | temps moyen : %%.2f ms (%%d inference(s))\n", e, dt * 1e3, n);
    return e < 1e-4f ? 0 : 2;
}
"""


def ecrire_main(dossier, n_in, n_out, actifs, morts, nb_total):
    (dossier / "main.c").write_text(MAIN_C % {
        "n_in": n_in, "n_out": n_out, "c": len(actifs), "nb": nb_total,
        "actifs": ", ".join(map(str, actifs))}, encoding="utf8")


def charger_opt_cpu():
    m = charger()
    optimiser(m)
    return m


if __name__ == "__main__":
    sys.exit(main())
