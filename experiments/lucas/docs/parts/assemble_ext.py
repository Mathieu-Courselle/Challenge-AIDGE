import html, os
D = r'D:\aidge_project\docs'
R = r'D:\aidge_project'

# ---------------- chronologie : notions + journaux
p = os.path.join(D, 'AIDGE_03_chronologie_complete.html')
s = open(p, encoding='utf8').read()
notions = open(os.path.join(D, 'parts', 'ch_notions.html'), encoding='utf8').read()
journaux = open(os.path.join(D, 'parts', 'ch_journaux.html'), encoding='utf8').read()
m = '<h2 class="chap" id="p1">'
assert m in s and 'id="pn"' not in s
s = s.replace(m, notions + '\n' + m, 1)
s = s.replace('</body>', journaux + '\n</body>', 1)
s = s.replace('<li><a href="#p1">Phase 1', '<li><a href="#pn">Notions nécessaires</a></li>\n<li><a href="#p1">Phase 1', 1)
s = s.replace('<li><a href="#aD">D — Glossaire</a></li>', '<li><a href="#aD">D — Glossaire</a></li>\n<li><a href="#aE">E — Journaux des mesures sur la carte</a></li>', 1)
open(p, 'w', encoding='utf8').write(s)

# ---------------- solution finale : code source commente
fichiers = [
 ('F.1', r'locod_sandbox\aidge_locod_optim\ga_locod_core.c', 'Programme LoCod (source du fichier unique ga_locod.c)',
  'Ordre de lecture conseillé : constantes et partie FPGA (accélérateur v2, CORPS_V2) ; tuile_cpu (produit matriciel int8 HWC) ; conv0_int16 ; structures de répartition (couche_t, prendre_debut, prendre_fin, travailleur_cpu) ; lancer_fpga / attendre_fpga ; conv_int8 ; gdnq_tache et le choix de version ; encoder_int8 ; mode flux (job_t, fil_fpga_flux, encoder_flux) ; charger_poids_fpga ; main. Les emplacements /*@@NOYAUX@@*/, /*@@IMAGE@@*/ et /*@@DONNEES@@*/ sont remplis par le générateur.'),
 ('F.2', r'export_aidge\bmshj2018-factorized\noyaux_acetone\noyaux_ga.h', 'Noyaux flottants de l\'export Acetone (repris dans le programme LoCod)',
  'Abstraction vectorielle (V_*), exécution parallèle (noyau_parallele), convolution (conv_canal, conv_tache, conv_f32), GDN creux (gdn_tache, gdn_f32).'),
 ('F.3', r'export_aidge\bmshj2018-factorized\noyaux_acetone\conv2d_rapide.jinja', 'Gabarit Acetone des convolutions', 'Émet un appel à conv_f32 et refuse les configurations non gérées.'),
 ('F.4', r'export_aidge\bmshj2018-factorized\noyaux_acetone\gdn.jinja', 'Gabarit Acetone du méta-opérateur GDN', 'Émet les tableaux CSR et l\'appel à gdn_f32.'),
 ('F.5', r'export_aidge\bmshj2018-factorized\optim_export_acetone.py', 'Optimisation Aidge et export Acetone', 'Fonctions dans l\'ordre d\'exécution : charger, elaguer_conv6, elaguer_gamma, fusionner_gdn, optimiser, executer_cpu, memoire_optimisee, GDNAcetone, main.'),
 ('F.6', r'locod_sandbox\aidge_locod_optim\gen_ga_locod.py', 'Générateur du fichier LoCod', 'Lecture des paramètres de l\'export, calibration, quantification, évaluation, émission des données, assemblage et contrôle.'),
 ('F.7', r'locod_sandbox\aidge_locod_optim\cycles_v2\mesure_v2.sh', 'Simulation au cycle près de l\'accélérateur', 'Bambu + Verilator avec les options de locod.sh ; fonction de test sim_top dans acc_v2_x4.c.'),
]
blocs = ['<h2 class="chap" id="aF">Annexe F — Code source commenté</h2>',
         '<p>Code source de la solution finale, tel qu\'il se trouve dans le dépôt. Les commentaires du code font partie de la documentation ; les guides ci-dessous indiquent l\'ordre de lecture.</p>']
for num, chemin, titre, guide in fichiers:
    texte = open(os.path.join(R, chemin), encoding='utf8', errors='replace').read().replace('\r\n', '\n')
    n = texte.count('\n') + 1
    blocs.append(f'<h3>{num} {html.escape(titre)}</h3>')
    blocs.append(f'<p><code>{html.escape(chemin.replace(chr(92), "/"))}</code> — {n} lignes. {html.escape(guide)}</p>')
    blocs.append('<pre class="src">' + html.escape(texte) + '</pre>')
annexe = '\n'.join(blocs)
p = os.path.join(D, 'AIDGE_02_solution_finale.html')
s = open(p, encoding='utf8').read()
assert 'id="aF"' not in s
s = s.replace('</body>', annexe + '\n</body>', 1)
s = s.replace('<li><a href="#aE">E — Glossaire</a></li>', '<li><a href="#aE">E — Glossaire</a></li>\n<li><a href="#aF">F — Code source commenté</a></li>', 1)
s = s.replace('</style>', 'pre.src{font-size:7.4pt;line-height:1.28;page-break-inside:auto;break-inside:auto;white-space:pre-wrap;word-break:break-all}\n</style>', 1)
open(p, 'w', encoding='utf8').write(s)
print('ok')
