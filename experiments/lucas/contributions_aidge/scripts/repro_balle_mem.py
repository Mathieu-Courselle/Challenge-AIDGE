"""Mesure : taille du tampon mémoire généré par Acetone pour le codeur Ballé g_a (64x64)."""
import os, re, glob
import aidge_core as ai
import aidge_backend_cpu  # noqa: F401
import aidge_onnx
import aidge_export_acetone as aea
import numpy as np

onnx_path = os.path.expanduser("~/aidge_project/balle/ga.onnx")
model = aidge_onnx.load_onnx(onnx_path)
model.compile(backend=aea.ExportLibAcetone._name, datatype=ai.dtype.float32, dims=[[1, 3, 64, 64]])
sched = ai.SequentialScheduler(model)
sched.generate_scheduling()

peak_bytes, _ = ai.mem_info.generate_optimized_memory_info(sched, wrapping=False)
peak_bytes = max(peak_bytes) if isinstance(peak_bytes, list) else peak_bytes
acts = sum(int(np.prod(n.get_operator().get_output(i).dims)) * 4
           for n in model.get_nodes() if n.type() != "Producer"
           for i in range(n.get_nb_outputs()))
out = os.path.expanduser("~/aidge_review/out_balle")
aea.export.scheduler_export(sched, out, aea.ExportLibAcetone,
                            memory_manager=ai.mem_info.generate_optimized_memory_info,
                            memory_manager_args={"wrapping": False})
src = open(glob.glob(out + "/dnn/src/forward.c")[0]).read()
mem = int(re.search(r"mem\[(\d+)\]", src).group(1))
print(f"Pic mémoire calculé par Aidge (octets)        : {peak_bytes:>12,}")
print(f"Somme de TOUTES les activations float32 (octets): {acts:>12,}")
print(f"Tableau 'mem' généré dans forward.c (octets)    : {mem:>12,}  (= x{mem / peak_bytes:.1f})")
