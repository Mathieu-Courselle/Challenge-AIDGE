"""Reproduction : export Acetone des convolutions comparé au backend CPU d'Aidge."""
import traceback
import aidge_core as ai
import aidge_backend_cpu  # noqa: F401
import aidge_benchmark as ab
import numpy as np
from aidge_export_acetone.tests.utils import run_exporter_comparison

rng = np.random.default_rng(0)


def fill_producers(model):
    for n in model.get_nodes():
        if n.type() == "Producer":
            t = n.get_operator().get_output(0)
            dims = t.dims if not callable(t.dims) else t.dims()
            n.get_operator().set_output(0, ai.Tensor(rng.standard_normal(dims).astype(np.float32)))


def build(nodes):
    m = ai.sequential(nodes)
    fill_producers(m)
    m.set_backend("cpu")
    m.set_datatype(ai.dtype.float32)
    return m


def case(title, make, shape):
    try:
        model = make()
        x = ab.NamedTensor("A", ai.Tensor(rng.standard_normal(shape).astype(np.float32)))
        run_exporter_comparison(model, (x,))
        print(f"[OK]    {title}")
    except AssertionError as e:
        print(f"[FAUX]  {title}")
        for line in str(e).splitlines()[:7]:
            if line.strip():
                print("        " + line)
    except Exception as e:  # noqa: BLE001
        print(f"[ERREUR] {title}: {type(e).__name__}: {str(e)[:300]}")


case("1. Conv2D 3->4, k5, stride 2, sans padding",
     lambda: build([ai.Conv2D(3, 4, [5, 5], stride_dims=[2, 2], name="c")]), (1, 3, 9, 9))
case("2. PaddedConv2D type Ballé : 3->4, k5, stride 2, pad 2",
     lambda: build([ai.PaddedConv2D(3, 4, [5, 5], stride_dims=[2, 2], padding_dims=[2, 2, 2, 2], name="c")]), (1, 3, 8, 8))
case("3. PaddedConv2D asymétrique pad=[0,1,2,3]",
     lambda: build([ai.PaddedConv2D(2, 3, [3, 3], padding_dims=[0, 1, 2, 3], name="c")]), (1, 2, 5, 5))
case("4. PaddedConv2D dilation 2, pad 2",
     lambda: build([ai.PaddedConv2D(2, 3, [3, 3], dilation_dims=[2, 2], padding_dims=[2, 2, 2, 2], name="c")]), (1, 2, 6, 6))
case("5. Pad(constant_value=2) puis Conv2D (fusion Pad->Conv2D)",
     lambda: build([ai.Pad(pads=[1, 1, 1, 1], constant_value=2.0, name="p"), ai.Conv2D(2, 3, [3, 3], name="c")]), (1, 2, 4, 4))
case("6. Conv2D sans biais (no_bias=True)",
     lambda: build([ai.Conv2D(2, 3, [3, 3], no_bias=True, name="c")]), (1, 2, 4, 4))
case("7. PaddedConv2D sans biais (no_bias=True)",
     lambda: build([ai.PaddedConv2D(2, 3, [3, 3], padding_dims=[1, 1, 1, 1], no_bias=True, name="c")]), (1, 2, 4, 4))
case("8. Conv2D batch=2",
     lambda: build([ai.Conv2D(2, 3, [3, 3], name="c")]), (2, 2, 4, 4))
case("9. ConvDepthWise2D (convolution par canal)",
     lambda: build([ai.ConvDepthWise2D(3, [3, 3], name="c")]), (1, 3, 5, 5))
