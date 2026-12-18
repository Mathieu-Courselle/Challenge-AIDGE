# Ajouts techniques inseres a la fin de chaque phase du document chronologique
EXT = {}

EXT['p2'] = r'''
<h3>Détail technique — installation et fonctionnement d'Acetone</h3>
<ul>
<li>Installation : <code class="w">pip install git+https://gitlab.eclipse.org/eclipse/aidge/aidge_export_acetone.git</code> dans <code>py_env_aidge</code> ; dépendance <code>acetone_nnet</code> (branche d'intégration Aidge) ; versions obtenues : aidge_export_acetone 0.4.0a0, acetone-nnet 1.0.post1, Aidge inchangé (0.10.1).</li>
<li>Chaque type d'opérateur supporté a une classe d'export dérivée de <code>ExportNodeAcetone</code> et un gabarit Jinja (<code>templates/kernel_forward/*.jinja</code>). Les types déclarés en float32 sont Conv2D, PaddedConv2D, Mul, Div, Sqrt, Add, etc. : tout l'export est flottant.</li>
<li><code>scheduler_export</code> parcourt le graphe dans l'ordre d'exécution, appelle le gestionnaire mémoire fourni, émet pour chaque nœud un bloc C lisant ses entrées et écrivant sa sortie à un décalage fixe d'un tableau unique <code>static unsigned char mem[]</code>, écrit les paramètres en tableaux constants (hexadécimal exact) et assemble <code>model_forward()</code>.</li>
<li>Le gestionnaire <code>generate_optimized_memory_info</code> réutilise un tampon dès que son tenseur n'est plus lu. Exemple final : la sortie de conv0 (512 Ko) et celle du GDN 1 coexistent au pire moment ; tout le reste se loge dans ces deux zones.</li>
</ul>
<pre>static unsigned char mem[1572864];           /* 1,57 Mo apres correction (6 291 456 avant) */
float *data_0_Conv_output_0 = (float*) (mem + 0);
float *data_1_Mul_output_0  = (float*) (mem + 524288);
float *data_1_Conv_output_0 = (float*) (mem + 1048576);</pre>
<h3>Détail technique — calcul des bornes à la génération (étape 1)</h3>
<p>Pour une sortie (m, n), le point d'entrée lu par la position (h, q) est (m·S + h − P, n·S + q − P). Il est dans l'image si 0 ≤ m·S + h − P &lt; H. Le gabarit calcule donc, pour chaque (h, q) :</p>
<div class="f">m<sub>min</sub> = ⌈(P − h) / S⌉ si h &lt; P, sinon 0 ; &nbsp; m<sub>max</sub> = min(OH, ⌊(H − 1 + P − h) / S⌋ + 1)</div>
<p>et de même pour les colonnes ; il émet une boucle aux bornes constantes par position, sauf si la plage est vide.</p>
<pre>for (int c = 0; c &lt; 128; ++c) {                     /* code genere, conv2 */
  for (m..) for (n..) yc[m][n] = b0;
  for (int i = 0; i &lt; 128; ++i) {
    {   const float p = wi[0][0];                     /* position (h=0, q=0) */
        if (p != 0) for (int m = 1; m &lt; 16; ++m)       /* bornes calculees : 1..16 */
          for (int n = 1; n &lt; 16; ++n) yr[n] += p * xr[n*2 + (-2)];
    }
    ...  24 autres positions
}}</pre>
<p>L'étape 2 traite 4 canaux de sortie dans le même corps (4 poids, 4 lignes de sortie, une seule lecture de l'entrée), ce qui a porté le temps de 74 à 25 ms en <code>-O3</code>.</p>
'''

EXT['p3'] = r'''
<h3>Détail technique — noyaux_ga.h, première organisation</h3>
<pre>conv_f32(x, CI, H, W, w, b, y, C, OH, OW, K, S, P)
  repartir les blocs de 4 canaux de sortie entre NB_THREADS fils
  pour chaque fil :
    y[c] = biais pour ses canaux
    pour i = 0..CI-1 :                         (version phase 3 ; inversee en phase 5)
      recopier le canal i avec bords nuls dans xp (au plus 68x68 flottants)
      pour chaque bloc de 4 canaux c : conv_canal(xp, i, c)

conv_canal : pour m (ligne de sortie), h (ligne du noyau) :
  pour n par paquets de 8 :  a0..a3 = y[c..c+3][m][n..n+3] ; b0..b3 = y[..][m][n+4..n+7]
    pour q = 0..K-1 : u = V_LD2(xr + 2n + q) ; v = V_LD2(xr + 2n + 8 + q)
                      a_j += u * w_j[h][q] ; b_j += v * w_j[h][q]       (8 VMLA)
    ranger a0..a3, b0..b3
  restes par 4 puis scalaires (meme ordre des termes)</pre>
<p><b>Budget de registres NEON</b> (16 registres Q) : 8 accumulateurs, 2 vecteurs d'entrée (une lecture <code>vld2</code> produit 2 registres dont un ignoré), 4 poids : 14 à 16, sans débordement.</p>
<h3>Détail technique — GDN dans Acetone</h3>
<pre>// data_1_GDN : GDN fusionne, 128 canaux, 32x32 pixels, gamma : 4048 non nuls sur 16384
float *data_1_GDN_output_0 = (float*) (mem + 524288);
{
    static const int data_1_GDN_row[129] = { 0, 31, 62, ... };
    static const unsigned short data_1_GDN_col[4048] = { ... };
    static const float data_1_GDN_val[4048] = { 0x1.2f3a4cp-7f, ... };
    gdn_f32(data_0_Conv_output_0, 128, 1024, data_1_GDN_row, data_1_GDN_col,
            data_1_GDN_val, data_1_beta_output_0, data_1_GDN_output_0);
}</pre>
<h3>Détail technique — fils d'exécution</h3>
<p><code>noyau_parallele(fn, args, taille, n)</code> crée n − 1 fils POSIX, exécute la part 0 dans le fil appelant, puis attend les autres ; si une création échoue, la part correspondante est calculée dans le fil appelant. <code>NB_THREADS = 1</code> supprime toute dépendance à pthreads. Le paramètre <code>noyaux_nb_fils</code> (ajouté en phase 5) permet d'en utiliser moins à l'exécution pour les mesures.</p>
'''

EXT['p4'] = r'''
<h3>Détail technique — l'accélérateur v1 (repris du portage balle)</h3>
<pre>struct param_conv  { int charger_poids; int x[3872]; int w[12800]; };   /* 66 692 octets */
struct result_conv { int acc[256]; };                                   /* 16 canaux x 4x4 */
static signed char wa[12800], wb[12800], wc[12800], wd[12800];          /* 4 banques */
- lecture des 3 872 mots d'entree (tuile 11x11x128, CHW) et depaquetage en octets (BRAM)
- si charger_poids : 12 800 mots de poids repartis dans les 4 banques (canaux 4g..4g+3)
- calcul : 4 canaux a la fois, ligne de 5 poids deroulee :
    a0 += wa[wi]*x0 + wa[wi+1]*x1 + ... + wa[wi+4]*x4   (idem a1..a3)   -> 20 MAC / iteration</pre>
<p>Quatre exemplaires (<code>conv_tile_0</code> à <code>conv_tile_3</code>) : <code>locod.sh</code> exige un nom par accélérateur. Les banques étant des variables globales, en logiciel (PC, simulation) les 4 « accélérateurs » les partageaient : rechargement des poids à chaque tuile dans ces modes (<code>poids_partages()</code>).</p>
<h3>Détail technique — répartition v1</h3>
<ul>
<li>Liste de l'accélérateur k : groupes de 16 canaux g = k, k + 4, k + 8… ; pour chaque groupe, les tuiles spatiales dans l'ordre. Ses poids ne changent qu'au changement de groupe.</li>
<li>Nombre de tuiles par image : conv2 8 groupes × 16 = 128 ; conv4 8 × 4 = 32 ; conv6 4 × 1 = 4 ; total 164.</li>
<li>Le fil principal lance les 4 accélérateurs, attend chacun dans l'ordre et le relance sur la tuile suivante de sa liste ; 2 fils CPU prennent la dernière tuile de la liste la plus longue sous un verrou.</li>
</ul>
<pre>#if defined(TARGET_pynqz2) || defined(TARGET_ultra96) || defined(TARGET_enclustra)
typedef struct { int phy_addr; int param_len; int result_len; void *mem_ptr; } locod_memoire_t;
extern locod_memoire_t *accel_memory;                /* table interne de locod.c */
#endif
...
dst = (struct param_conv *)accel_memory[k].mem_ptr;  /* ecriture directe */
memcpy(dst-&gt;x, P[k].x, sizeof(P[k].x));
if (charger) memcpy(dst-&gt;w, poids_du_groupe, 51200);
dst-&gt;charger_poids = charger;
start_accelerator(k);</pre>
<h3>Détail technique — sortie du programme v1 (PC, sans LoCod)</h3>
<pre>Image de test integree (0300724_000.png)
A. flottant, tout CPU (= Aidge)    :     9.1 ms
B. int8, convolutions CPU seul     :    39.9 ms  (conv0+GDN 2.0 | conv2/4/6 37.9, tuiles CPU 164 / FPGA 0)
C. int8, convolutions FPGA seul    :    53.3 ms  (... tuiles CPU 0 / FPGA 164)
D. int8, convolutions FPGA + CPU   :    24.6 ms  (... tuiles CPU 94 / FPGA 70)
int8 : B, C et D identiques bit a bit : OUI
A / Python flottant : ecart max 3.05e-05, symboles differents 0
D / Python int8     : ecart max 0.00e+00, symboles differents 0
Verification : OK</pre>
<p>Sur PC, les « accélérateurs » sont la fonction C exécutée par le processeur et la tuile int8 n'avait pas de chemin vectoriel x86 : ces temps ne présument pas de la carte.</p>
'''

EXT['p5'] = r'''
<h3>Détail technique — convolution flottante avant / après</h3>
<pre>AVANT (phase 3)                               APRES (phase 5)
pour chaque fil :                             fil appelant : xp = entree bordee complete
  y = biais (64 canaux : 256 Ko pour conv0)   pour chaque fil :
  pour i = 0..CI-1 :                            pour chaque bloc de 4 canaux c :
    border le canal i                             y[c..c+3] = biais (16 Ko pour conv0)
    pour chaque bloc c : conv_canal(i, c)         pour i = 0..CI-1 : conv_canal(xp[i], i, c)
=> toutes les sorties du fil relues            => le bloc de sortie reste dans le cache L1
   5 x CI fois</pre>
<p>Pour chaque sortie, l'ordre des termes (i, puis h, puis q) est le même dans les deux versions : le résultat reste identique bit à bit.</p>
<h3>Détail technique — arrondi par constante magique</h3>
<p>Pour un flottant v avec |v| &lt; 2<sup>22</sup>, l'addition de M = 1,5·2<sup>23</sup> = 12 582 912 place v dans une plage où l'écart entre deux flottants consécutifs vaut 1 : le résultat est arrondi à l'entier le plus proche (au pair en cas d'égalité, mode par défaut). La soustraction de M rend l'entier exactement. Sans <code>-ffast-math</code>, le compilateur ne simplifie pas (v + M) − M.</p>
<h3>Détail technique — préparation de la tuile int8 par vld2_s8</h3>
<table>
<tr><th>Colonne kx du noyau</th><th>Pixels lus pour ox = 0..3</th><th>Source</th></tr>
<tr><td>0</td><td>x[0], x[2], x[4], x[6]</td><td>pairs, voies 0–3</td></tr>
<tr><td>1</td><td>x[1], x[3], x[5], x[7]</td><td>impairs, voies 0–3</td></tr>
<tr><td>2</td><td>x[2], x[4], x[6], x[8]</td><td>pairs, voies 1–4 (<code>vextq</code> de 1)</td></tr>
<tr><td>3</td><td>x[3], x[5], x[7], x[9]</td><td>impairs, voies 1–4</td></tr>
<tr><td>4</td><td>x[4], x[6], x[8], x[10]</td><td>pairs, voies 2–5 (<code>vextq</code> de 2)</td></tr>
</table>
<p>Une lecture de 16 octets par ligne de la tuile (d'où 16 octets de marge en fin de tampon), 2 extensions en int16 et 5 rangements remplacent ≈ 80 accès élémentaires.</p>
'''

EXT['p6'] = r'''
<h3>Détail technique — règle adaptative</h3>
<p>À l'instant où un accélérateur est libre, il reste R tuiles dans toutes les listes. S'il en prend une, les n fils CPU finiront les R − 1 autres en (R − 1)·d<sub>CPU</sub>/n. Si cette durée est inférieure à d<sub>FPGA</sub>, la tuile du FPGA finirait après tout le reste : il la refuse. Les durées sont mises à jour par moyenne glissante d ← 0,8·d + 0,2·mesure (première mesure prise telle quelle). La règle n'agit qu'en mode D et une fois les deux durées connues.</p>
<h3>Détail technique — registres de la tuile int8 v2</h3>
<p>Par paire de canaux : 8 accumulateurs int32x4 (8 registres Q) + 2 registres pour les colonnes + 14 vecteurs de poids int16x4 (7 registres Q) = 17 &gt; 16 : le compilateur débordait en mémoire. Chargement des poids 4 par 4 juste avant les 4 positions qui les utilisent : 11 registres.</p>
'''

EXT['p7'] = r'''
<h3>Détail technique — micro-noyau int8 HWC</h3>
<pre>pour o (par 4 canaux), p (par 2 pixels) :
  s0a..s3b = 0                                   8 accumulateurs int32x4
  pour k = 0..24 :                               position du noyau (table off[k])
    pour c = 0..127 par 16 :
      va = x[pixel p][k][c..c+15], vb = x[pixel p+1][k][c..c+15]
      pour j = 0..3 :  wv = w[o+j][k][c..c+15]
        t = vmull_s8(bas(wv), bas(va)) ; t = vmlal_s8(t, haut(wv), haut(va)) ; s_ja = vpadal(s_ja, t)
        t = vmull_s8(bas(wv), bas(vb)) ; t = vmlal_s8(t, haut(wv), haut(vb)) ; s_jb = vpadal(s_jb, t)
  acc[o+j][p] = somme des 4 voies de s_ja ; acc[o+j][p+1] = somme de s_jb</pre>
<p>Par itération (k, tranche de 16) : 6 chargements, 8 <code>vmull</code>, 8 <code>vmlal</code>, 8 <code>vpadal</code> pour 128 MAC. Une tuile de 16 canaux × 16 pixels = 32 micro-blocs × 200 itérations.</p>
<h3>Détail technique — conv0 entier</h3>
<pre>pour c (par 4 canaux), m (ligne de sortie), n (par 8 pixels) :
  a0..a3, b0..b3 = 0                             accumulateurs int32x4 en registres
  pour i = 0..2, h = 0..4 :
    xr = xp[i][2m+h] + 2n
    w_j = poids [c+j][i][h][0..3], v_j = poids [c+j][i][h][1..4]   (q = 4 dans la voie 3 de v_j)
    pour q = 0..4 : x = vld2q_s16(xr + q).val[0]                  (8 pixels pairs)
                    a_j += bas(x) * w_j[q] ; b_j += haut(x) * w_j[q]   (vmlal_lane_s16)
  z[c+j][m][n..n+7] = (float)a_j,b_j * S0C[c+j] + B0[c+j]</pre>
<h3>Détail technique — banc d'essai FPGA</h3>
<p>Sur une entrée nulle, poids du groupe déjà chargés : 8 tuiles successives sur l'accélérateur 0 (temps moyen par tuile), puis 8 séries de 4 tuiles lancées ensemble sur les 4 accélérateurs (temps moyen par série). Si la série coûte autant qu'une tuile, la latence par accès domine ; si elle coûte 4 tuiles, la contention sur le port partagé domine. Résultat : 4,24 ms contre 6,95 ms, intermédiaire, avec ≈ 1,7 ms de lecture par tuile sérialisée.</p>
'''

EXT['p8'] = r'''
<h3>Détail technique — corps de l'accélérateur v2</h3>
<pre>for (i = 0; i &lt; X_MOTS/2; i++) { xe[i] = p-&gt;x[2i]; xo[i] = p-&gt;x[2i+1]; }      /* 1 936 iterations */
if (p-&gt;charger_poids)                                                          /* une seule fois  */
  for (j = 0; j &lt; 8; j++) for (i = 0; i &lt; 400; i++) {
    d = j*400 + i ; s = (8j)*800 + 2i ;
    e0[d] = w[s] ; o0[d] = w[s+1] ; e1[d] = w[s+800] ; ... o7[d] = w[s+5601] ; }
for (px = 0; px &lt; 16; px++) for (j = 0; j &lt; 8; j++) {
  s0..s7 = 0 ; wi = j*400 ;
  for (ky..5) for (kx..5) {
    xi = ((2oy+ky)*11 + 2ox+kx)*16 ;
    for (c = 0; c &lt; 16; c += 2) {
      a0 = xe[xi+c], a1 = xe[xi+c+1], b0 = xo[xi+c], b1 = xo[xi+c+1] ;
      s_b += DOT4(a0,e_b[wi]) + DOT4(a1,e_b[wi+1]) + DOT4(b0,o_b[wi]) + DOT4(b1,o_b[wi+1])  (b = 0..7)
      wi += 2 ; } }
  acc[(8j+b)*16 + px] = s_b ; }</pre>
<p>DOT4(a, b) = somme des 4 produits des octets signés de a et b. Mot cw = canaux 4cw..4cw+3 ; e contient les mots pairs, o les impairs.</p>
<h3>Détail technique — correspondance tâche ↔ calcul</h3>
<ul>
<li>conv2 : liste a (accélérateur a), tâche t = tuile spatiale s (0..15) ; canaux 64a..64a+63, soit les groupes de 16 canaux 4a..4a+3.</li>
<li>Une tâche prise par le CPU = 4 appels de <code>tuile_cpu</code> (un par groupe) ; une tâche prise par le FPGA = un appel, dont le résultat est rangé groupe par groupe.</li>
<li>Durées ramenées à une tâche de 64 canaux pour la règle adaptative (une tuile CPU de conv4 compte pour un quart).</li>
</ul>
<h3>Détail technique — fichiers et compatibilité</h3>
<p>Le circuit v2 et le programme v2 forment un couple (2 accélérateurs, nouvelles structures) ; la version v1 reste dans <code>build/aidge_locod_optim/</code>, la v2 dans <code>build/aidge_locod_v2/</code>. La génération du circuit et la compilation du programme CPU sont séparables : tant que la partie FPGA du source est inchangée (vérifié par comparaison), un nouveau <code>locod-cpu</code> fonctionne avec le même <code>fpga.bin</code>.</p>
'''

EXT['p11'] = r'''
<h3>Détail technique — déroulement du mode flux</h3>
<pre>creer le fil FPGA (SCHED_FIFO si possible)
conv0 + GDN de l'image 0 -> h1[0] ; publier(0)
pour n = 0..N-1 :
  si n+1 &lt; N : conv0 + GDN de l'image n+1 -> h1[(n+1)%2]
  lancer 2 fils d'aide sur conv2(n) (taches prises par la fin) ; les attendre
  attendre que les 32 taches de conv2(n) soient terminees (variable de condition)
  si n+1 &lt; N : publier(n+1)
  GDN 3, conv4, GDN 5, conv6 de l'image n -> y[n]
signaler la fin au fil FPGA ; l'attendre

fil FPGA : boucle
  pour chaque accelerateur libre : tache = debut de liste de l'image publiee la plus ancienne
                                   (au-dela de la reserve PART_CPU) ; lancer
  si aucun lancement : attendre une publication ou la fin
  pour chaque accelerateur actif : attendre (sommeil programme), ranger, signaler</pre>
<p>Le double tampon est sûr : l'image n+1 réutilise les tampons de l'image n−1, dont conv2 est terminé et dont la fin (GDN 3 à conv6) a été calculée avant.</p>
'''

import re
p = 'AIDGE_03_chronologie_complete.html'
s = open(p, encoding='utf8').read()
order = ['p1','p2','p3','p4','p5','p6','p7','p8','p9','p10','p11','p12']
for i, ph in enumerate(order[:-1]):
    if ph in EXT:
        nxt = order[i+1]
        marker = '<h2 class="chap" id="%s">' % nxt
        assert marker in s, nxt
        s = s.replace(marker, EXT[ph] + '\n' + marker, 1)
# l'ajout p2 concerne aussi l'installation (phase 1) : il est place en fin de phase 2, ce qui suit l'ordre de lecture
open(p, 'w', encoding='utf8').write(s)
print('ok', len(s))
