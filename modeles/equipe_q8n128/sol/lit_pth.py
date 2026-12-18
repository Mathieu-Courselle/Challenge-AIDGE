"""Lecture d'un checkpoint PyTorch (.pth.tar au format zip) SANS PyTorch : renvoie {nom: ndarray}. Usage : python3 lit_pth.py fichier.pth.tar"""
import zipfile, pickle, sys, collections
import numpy as np

_T = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "HalfStorage": "<f2", "LongStorage": "<i8", "IntStorage": "<i4", "ShortStorage": "<i2", "CharStorage": "i1", "ByteStorage": "u1", "BoolStorage": "?"}
class _Stockage:
    def __init__(self, cle, dtype): self.cle, self.dtype = cle, dtype
def _rebuild(storage, offset, size, stride, *a):
    return ("tenseur", storage, offset, tuple(size), tuple(stride))
class _U(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "_rebuild_tensor_v2": return _rebuild
        if name in _T: return name
        if name == "OrderedDict": return collections.OrderedDict
        if module.startswith("torch"): return lambda *a, **k: None
        return super().find_class(module, name)
    def persistent_load(self, pid):
        return _Stockage(pid[2], _T[pid[1]] if isinstance(pid[1], str) else _T[pid[1].__name__] if hasattr(pid[1], "__name__") else "<f4")

def lire(chemin):
    z = zipfile.ZipFile(chemin); pkl = [n for n in z.namelist() if n.endswith("data.pkl")][0]; base = pkl[:-8]
    obj = _U(z.open(pkl)).load()
    def conv(v):
        if isinstance(v, tuple) and v and v[0] == "tenseur":
            _, st, off, size, stride = v
            a = np.frombuffer(z.read(base + "data/" + st.cle), dtype=st.dtype)
            n = int(np.prod(size)) if size else 1
            return np.lib.stride_tricks.as_strided(a[off:], shape=size, strides=[s * a.itemsize for s in stride]).copy() if size else a[off:off + 1].copy()
        return v
    sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    return {k: conv(v) for k, v in sd.items() if isinstance(v, tuple)}

if __name__ == "__main__":
    for k, v in lire(sys.argv[1]).items(): print("%-60s %s %s" % (k, v.dtype, v.shape))
