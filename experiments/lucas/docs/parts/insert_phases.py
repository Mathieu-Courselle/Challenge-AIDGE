import re
p = r'D:\aidge_project\docs\AIDGE_03_chronologie_complete.html'
s = open(p, encoding='utf8').read()
assert 'id="p12b"' not in s
ext = open(r'D:\aidge_project\docs\parts\ch_phases_ext.html', encoding='utf8').read()
blocs = dict(re.findall(r'<!--@@(p\d+)-->\n(.*?)(?=\n<!--@@p\d+-->|\Z)', ext, re.S))
# bloc de la phase k insere avant le titre de la phase suivante ; p11 et p12 avant les travaux connexes
cible = {'p1': 'p2', 'p2': 'p3', 'p3': 'p4', 'p4': 'p5', 'p5': 'p6', 'p6': 'p7', 'p7': 'p8',
         'p8': 'p9', 'p9': 'p10', 'p10': 'p11'}
for k, suiv in cible.items():
    m = f'<h2 class="chap" id="{suiv}">'
    assert s.count(m) == 1, m
    s = s.replace(m, blocs[k] + '\n' + m, 1)
m = '<h2 class="chap" id="p12">'
assert s.count(m) == 1
s = s.replace(m, blocs['p11'] + '\n' + blocs['p12'] + '\n' + m, 1)
toc = '<li><a href="#p12">'
assert s.count(toc) == 1
s = s.replace(toc, '<li><a href="#p12b">Phase 12 — Étude des limites : passer sous 10 ms</a></li>\n' + toc, 1)
open(p, 'w', encoding='utf8').write(s)
print('ok', len(blocs))
