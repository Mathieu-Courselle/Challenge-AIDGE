import sys, torch, torch.nn as nn, torch.nn.functional as F
import onnx, onnxruntime as ort
from compressai.zoo import bmshj2018_factorized
from compressai.layers import GDN

import modele_q8   # poids d'origine, ou modele affine : --ckpt affine_q8.pth.tar
Q = 8
NOM = modele_q8.nom_demande()
net = modele_q8.charger(modele_q8.ckpt_demande())

class XGDN(nn.Module):
    """GDN/IGDN reecrit avec des operateurs ONNX standard."""
    def __init__(self, g):
        super().__init__()
        C = g.beta.shape[0]
        with torch.no_grad():
            self.register_buffer("gamma", g.gamma_reparam(g.gamma).reshape(C, C, 1, 1).clone())
            self.register_buffer("beta", g.beta_reparam(g.beta).clone())
        self.inverse = bool(g.inverse)
    def forward(self, x):
        n = torch.sqrt(F.conv2d(x * x, self.gamma, self.beta))
        return x * n if self.inverse else x / n

def convert(seq):
    return nn.Sequential(*[XGDN(m) if isinstance(m, GDN) else m for m in seq]).eval()

ga, gs = convert(net.g_a), convert(net.g_s)
x = torch.rand(1, 3, 64, 64)
with torch.no_grad():
    y = ga(x)
    print("encodeur : entree", tuple(x.shape), "-> sortie", tuple(y.shape))
    print("ecart avec le modele d'origine : encodeur", float((ga(x) - net.g_a(x)).abs().max()),
          "| decodeur", float((gs(y) - net.g_s(y)).abs().max()))

def export(model, dummy, path, i, o):
    try:
        torch.onnx.export(model, dummy, path, input_names=[i], output_names=[o], opset_version=13, dynamo=False)
    except Exception as e:
        print("exporteur classique indisponible :", repr(e)[:200], "-> essai avec l'exporteur dynamo")
        torch.onnx.export(model, (dummy,), path, input_names=[i], output_names=[o], dynamo=True)

def check(model, dummy, path):
    with torch.no_grad(): ref = model(dummy).numpy()
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = s.run(None, {s.get_inputs()[0].name: dummy.numpy()})[0]
    ops = sorted({n.op_type for n in onnx.load(path).graph.node})
    print(f"{path} : sortie {out.shape} | ecart max onnx/pytorch {abs(ref - out).max():.2e} | operateurs : {ops}")

# qualite 3 : ga.onnx / gs.onnx (noms historiques) ; autre qualite Q : ga_qQ.onnx / gs_qQ.onnx
suf = "_" + NOM             # --nom q8 (defaut) ou q8n128 (codeur elague)
export(ga, x, f"ga{suf}.onnx", "x", "y"); check(ga, x, f"ga{suf}.onnx")
export(gs, y, f"gs{suf}.onnx", "y", "x_hat"); check(gs, y, f"gs{suf}.onnx")
