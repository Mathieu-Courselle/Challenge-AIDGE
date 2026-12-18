"""Reproduction : export Acetone de l'opérateur Pad comparé au backend CPU d'Aidge."""
import traceback
import aidge_core as ai
import aidge_backend_cpu  # noqa: F401
import aidge_benchmark as ab
import numpy as np
from aidge_export_acetone.tests.utils import run_exporter_comparison

rng = np.random.default_rng(0)


def single(node):
    m = ai.sequential([node])
    m.set_backend("cpu")
    m.set_datatype(ai.dtype.float32)
    return m


def case(title, model, shape):
    x = ab.NamedTensor("A", ai.Tensor(rng.standard_normal(shape).astype(np.float32)))
    try:
        run_exporter_comparison(model, (x,))
        print(f"[OK]    {title}")
    except AssertionError as e:
        msg = str(e).splitlines()
        print(f"[FAUX]  {title}")
        for line in msg[:8]:
            if line.strip():
                print("        " + line)
    except Exception as e:  # noqa: BLE001
        print(f"[ERREUR] {title}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=2)


case("A. Pad 4D, pads sur toutes les dims, constante 0 (cas du test officiel)",
     single(ai.Pad(pads=[0, 0, 1, 1, 0, 0, 1, 1], name="p")), (1, 2, 3, 3))
case("B. Pad 4D, pads=[1,1,1,1] (format court, axes H,W par défaut)",
     single(ai.Pad(pads=[1, 1, 1, 1], name="p")), (1, 2, 3, 3))
case("C. Pad 4D, toutes dims, constant_value=3.0",
     single(ai.Pad(pads=[0, 0, 1, 1, 0, 0, 1, 1], constant_value=3.0, name="p")), (1, 2, 3, 3))
case("D. Pad 4D, toutes dims, mode EDGE",
     single(ai.Pad(pads=[0, 0, 1, 1, 0, 0, 1, 1], mode=ai.PaddingMode.EDGE, name="p")), (1, 2, 3, 3))
case("E. Pad 4D, toutes dims, mode REFLECT",
     single(ai.Pad(pads=[0, 0, 1, 1, 0, 0, 1, 1], mode=ai.PaddingMode.REFLECT, name="p")), (1, 2, 3, 3))
