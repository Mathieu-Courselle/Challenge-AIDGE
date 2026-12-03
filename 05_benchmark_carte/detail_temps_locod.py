"""Detail des temps de la chaine de l'equipe (locod-cpu + FPGA) sur la carte, par etape et par couche.
Lit ce que la carte a deja ecrit : locod_data/flux_diag.txt (modes A a E + details), locod_data/flux_resultats.txt (flux),
locod_data/rans_resultats.txt (codage rANS). Ne relance rien sur la carte.
Usage (dans 05_benchmark_carte) :  python3 detail_temps_locod.py [dossier]     dossier : locod_data/ par defaut, ou une archive
  ex : python3 detail_temps_locod.py ../modeles/equipe_q8n128/resultats/locod-cpu_13_fpga_8"""
import re, sys, os

D = (sys.argv[1] if len(sys.argv) > 1 else "locod_data").rstrip("/") + "/"
def lit(f):
    try: return open(D + f).read()
    except OSError: return ""
diag, flux, rans = lit("flux_diag.txt"), lit("flux_resultats.txt"), lit("rans_resultats.txt")
F = r"([\d.]+)"
if not diag: sys.exit("%sflux_diag.txt introuvable : lancer mesure_locod_complete.sh (ou donner le dossier d'une archive)" % D)

modes = {}
for m in re.finditer(r"^([A-E])\. ([^:\n]*?)\s*:\s+" + F + r" ms(?:\s+par image)?\s*(?:\(conv0\+GDN\s+" + F + r" ms \| conv2/4/6\s+" + F + r" ms, tuiles CPU\s+(\d+) / FPGA\s+(\d+)\))?", diag, re.M):
    k = m.group(1); modes[k] = dict(nom=m.group(2).strip(), total=float(m.group(3)),
        c0=float(m.group(4)) if m.group(4) else None, c246=float(m.group(5)) if m.group(5) else None,
        tcpu=int(m.group(6)) if m.group(6) else None, tfpga=int(m.group(7)) if m.group(7) else None)
mflux = re.findall(r"flux de \d+ images : [\d.]+ ms au total, " + F + r" ms par image \(tuiles conv2 CPU (\d+) / FPGA (\d+)", flux + "\n" + diag)
t_flux = sum(float(a) for a, _, _ in mflux) / len(mflux) if mflux else (modes["E"]["total"] if "E" in modes else None)
fl_cpu, fl_fpga = (sum(int(b) for _, b, _ in mflux), sum(int(c) for _, _, c in mflux)) if mflux else (0, 0)
r = re.search(r"moyenne " + F + r" ms, maximum", rans); t_rans = float(r.group(1)) if r else None
cl = re.search(r"conv2/conv4/conv6 : B " + "/".join([F] * 3) + r" ms \| C " + "/".join([F] * 3) + r" ms \| D " + "/".join([F] * 3) + " ms", diag)
bd = re.search(r"B : conv0 " + F + r" ms, GDN \+ quantification " + F + r" ms(?: \(GDN exact du mode A : " + F + r" ms\))?", diag) or \
     re.search(r"B : conv0 " + F + r" ms, GDN " + F + r" ms, quantification " + F + " ms", diag)
cc = re.search(r"C : preparation et copie des tuiles par le CPU " + F + r" ms, attente du FPGA " + F + " ms", diag)
cw = re.search(r"chargement des poids de conv2 dans le FPGA \(une fois\) : " + F + " ms", diag)
bf = re.search(r"banc FPGA[^:]*: 1 accelerateur seul " + F + r" ms[^|]*\| (\d) accelerateurs ensemble " + F + r" ms pour (\d) t", diag)
def p(x, tot): return "%4.0f %%" % (100 * x / tot) if tot else "   - "

print("=" * 92); print("DETAIL DES TEMPS (ms par image, carte PYNQ-Z2) - source : %s" % D); print("=" * 92)
print("\n1. Les configurations de locod-cpu (image seule, sauf E)")
print("   %-36s %9s %12s %12s   %s" % ("configuration", "total", "conv0+GDN", "conv2/4/6", "tuiles conv2 CPU / FPGA"))
for k in "ABCDE":
    if k in modes:
        m = modes[k]
        print("   %-36s %9.1f %12s %12s   %s" % ("%s. %s" % (k, m["nom"]), m["total"], "%.1f" % m["c0"] if m["c0"] is not None else "-", "%.1f" % m["c246"] if m["c246"] is not None else "-",
              "%d / %d" % (m["tcpu"], m["tfpga"]) if m["tcpu"] is not None else ""))
if "A" in modes and t_flux: print("   -> gain de la chaine finale (flux + rANS) sur le flottant tout CPU : x%.1f" % (modes["A"]["total"] / (t_flux + (t_rans or 0))))

if "D" in modes and modes["D"]["c0"] is not None:
    m = modes["D"]; print("\n2. Image seule, configuration D (FPGA + CPU) : %.1f ms" % m["total"])
    print("   conv0 + GDN (CPU, float)      %7.1f ms  %s" % (m["c0"], p(m["c0"], m["total"])))
    print("   conv2 / conv4 / conv6         %7.1f ms  %s" % (m["c246"], p(m["c246"], m["total"])))
    if cl:
        v = [float(x) for x in cl.groups()]
        print("     par couche (g_a.2 / g_a.4 / g_a.6)   B CPU seul : %.1f / %.1f / %.1f ms   C FPGA seul : %.1f / %.1f / %.1f   D FPGA+CPU : %.1f / %.1f / %.1f" % tuple(v))
        d = v[6:9]; print("     part de chaque couche en D : conv2 %s | conv4 %s | conv6 %s" % (p(d[0], sum(d)), p(d[1], sum(d)), p(d[2], sum(d))))
    if m["tcpu"] is not None: print("   conv2 : %d tuiles CPU, %d tuiles FPGA (FPGA : %s)" % (m["tcpu"], m["tfpga"], p(m["tfpga"], m["tcpu"] + m["tfpga"]).strip()))

bdt = None
if bd:
    g = bd.groups()
    if "GDN + quantification" in bd.group(0): bdt = "conv0 %s ms | GDN + quantification %s ms" % (g[0], g[1])
    else: bdt = "conv0 %s ms | GDN %s ms | quantification %s ms" % g[:3]
if bdt or cc or cw or bf: print("\n3. Details de locod-cpu")
if bdt: print("   mode B (CPU seul), dans conv0 + GDN : " + bdt)
if cc: print("   mode C (FPGA seul) : preparation et copie des tuiles par le CPU %.1f ms, attente du FPGA %.1f ms" % (float(cc.group(1)), float(cc.group(2))))
if cw: print("   chargement des poids de conv2 dans le FPGA (une seule fois, HORS mesure) : %.1f ms" % float(cw.group(1)))
if bf: print("   banc FPGA, une tache de conv2 : 1 accelerateur seul %.2f ms ; %s ensemble %.2f ms pour %s taches" % (float(bf.group(1)), bf.group(2), float(bf.group(3)), bf.group(4)))

if t_flux:
    tot = t_flux + (t_rans or 0)
    print("\n4. Duree annoncee (en flux, FPGA en continu, par image)")
    print("   encodeur g_a en flux           %7.1f ms  %s   (%d mesures)" % (t_flux, p(t_flux, tot), len(mflux)))
    if t_rans is not None: print("   symboles + codage rANS (carte) %7.2f ms  %s" % (t_rans, p(t_rans, tot)))
    print("   TOTAL image brute -> octets    %7.1f ms   (seuil Legendaire : 500 ms)" % tot)
    if fl_cpu + fl_fpga: print("   en flux, conv2 : FPGA %s des tuiles, CPU %s" % (p(fl_fpga, fl_cpu + fl_fpga).strip(), p(fl_cpu, fl_cpu + fl_fpga).strip()))
    if "D" in modes and modes["D"]["c0"] is not None:
        rest = t_flux - modes["D"]["c0"]
        print("   ordre de grandeur (deduit, non mesure) : en flux, si conv0+GDN reste a %.1f ms, il reste ~%.1f ms pour conv2/4/6" % (modes["D"]["c0"], rest))
