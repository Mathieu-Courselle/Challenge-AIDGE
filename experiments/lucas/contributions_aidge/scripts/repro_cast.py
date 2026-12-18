"""Bug Cast : un Cast placé après un autre opérateur."""
import aidge_core as ai
import aidge_backend_cpu  # noqa: F401
import aidge_benchmark as ab
import numpy as np
from aidge_export_acetone.tests.utils import run_exporter_comparison

x = (np.arange(16, dtype=np.float32) - 8).reshape(1, 1, 4, 4)
for title, nodes in [
    ("Cast seul (cas du test officiel)", [ai.Cast(ai.dtype.int32, name="k")]),
    ("Abs -> Cast int32", [ai.Abs(name="a"), ai.Cast(ai.dtype.int32, name="k")]),
    ("ReLU -> Cast float32 (Cast sans effet)", [ai.ReLU(name="r"), ai.Cast(ai.dtype.float32, name="k")]),
]:
    m = ai.sequential(nodes)
    m.set_backend("cpu")
    m.set_datatype(ai.dtype.float32)
    try:
        run_exporter_comparison(m, (ab.NamedTensor("A", ai.Tensor(x)),))
        print(f"[OK]    {title}")
    except AssertionError:
        print(f"[FAUX]  {title}")
    except Exception as e:  # noqa: BLE001
        print(f"[ERREUR] {title}: {type(e).__name__} (le C généré ne compile pas)")
