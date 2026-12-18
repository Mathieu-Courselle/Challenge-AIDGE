/*
 * Codeur g_a de Balle (bmshj2018-factorized, QUALITE 8 : N = 192 canaux, 320 latents) optimise dans
 * Aidge, exporte avec Acetone, puis reparti CPU / FPGA pour LoCod (PYNQ-Z2 : 2 x Cortex-A9 + Artix-7).
 * Fichier GENERE par gen_ga_locod.py a partir de ga_locod_core.c : modifier ga_locod_core.c.
 * (Version q8, separee du programme q3 de ../aidge_locod_optim.)
 *
 *  image 64x64 RGB
 *   -> conv0 5x5/2 (3 -> 192) + GDN     CPU, conv0 en entiers, GDN flottant (NEON, 2 fils)
 *   -> quantification int8 (une echelle par canal, compensee dans les poids), fusionnee au GDN
 *   -> conv2 5x5/2 (192 -> 192)          int8 : 80 canaux sur l'accelerateur FPGA v3 (poids gardes
 *                                         dans sa BRAM) ou le CPU, 112 canaux sur le CPU (NEON) ;
 *                                         resultat identique bit a bit quel que soit l'executant
 *   -> GDN, int8
 *   -> conv4 5x5/2 (192 -> 192)          int8, CPU (NEON)
 *   -> GDN, int8
 *   -> conv6 5x5/2 (192 -> NB_LATENTS)   canaux latents actifs seulement (les autres sont morts)
 *   -> latents y : NB_LATENTS x 4 x 4 float32
 *
 * Usage : ./locod-cpu [image.png|image.ppm|image.bin] [latents.bin]
 *         ./locod-cpu --flux image1.png image2.png ...      (serie d'images -> latents_flux.bin)
 *   sans image : image de test integree, comparee a la sortie attendue (Python).
 *   Modes mesures : A. flottant CPU (= export Acetone, identique bit a bit a Aidge) ;
 *     B. int8 CPU seul ; C. int8, l'accelerateur fait ses 80 canaux de conv2, le CPU le reste ;
 *     D. int8, conv2 reparti dynamiquement FPGA + CPU (production, -> latents.bin) ;
 *     E. flux : FPGA occupe en continu sur conv2 de l'image suivante.
 *   Sans FPGA (gen_ga_locod.py --sans-fpga, AVEC_FPGA = 0) : A, B et flux CPU ; latents = B.
 *
 * Regles LoCod : les mots-cles lus par locod.sh n'apparaissent que dans les vrais appels du main.
 * Compilation sans LoCod (verification sur PC) : gcc -DSANS_LOCOD -O2 -pthread ga_locod.c -lm
 */
/* ---- CONFIGURATION (ecrite par gen_ga_locod.py) ---- */
/*@@CONFIG@@*/
#ifndef CIN
#error "fichier a generer avec gen_ga_locod.py (CIN, AVEC_FPGA, QUALITE)"
#endif
#if CIN != 192 || (AVEC_FPGA != 0 && AVEC_FPGA != 3)
#error "programme q8 : CIN = 192, AVEC_FPGA = 0 ou 3"
#endif
#if !AVEC_FPGA && !defined(SANS_LOCOD)
#define SANS_LOCOD                 /* sans FPGA, le programme n'utilise pas LoCod */
#endif

#ifndef LOCOD_FPGA
#ifndef SANS_LOCOD
#include "locod.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#endif //LOCOD_FPGA

/* CIN : canaux d'entree des 3 convolutions int8 (= N), defini dans la CONFIGURATION */
#if CIN % 16 != 0
#error "CIN doit etre multiple de 16 (micro-noyaux NEON par paquets de 16 octets)"
#endif
#define TO     16                 /* canaux de sortie par tuile CPU                     */
#define OT     4                   /* tuile de sortie OT x OT                            */
#define IT     (2 * OT + 3)        /* tuile d'entree correspondante (noyau 5, pas 2)     */

/* ======================= Partie FPGA (vue par Bambu) ======================= */
/* Accelerateur v3 : UN accelerateur qui garde en permanence les poids int8 de CA = 80 des 192 canaux
   de sortie de conv2 (80 x 192 x 25 = 384 ko de BRAM), charges une fois au demarrage ; les 112
   autres canaux sont calcules par le CPU. Une tache = 80 canaux x 4x4 pixels, sur les 192 canaux
   d'entree. Entree : 11x11 pixels, 48 mots de 4 canaux par pixel, coupee en mots pairs / impairs ;
   poids : 16 banques (canal o = 16 j + b dans la banque b, j = 0..4), coupees en mots pairs /
   impairs : 32 memoires de 3 000 mots (3 blocs BRAM de 1 024 mots, presque pleins) + 2 x 2 904 mots
   d'entree, 102 blocs BRAM sur 140. Chaque iteration lit 4 mots d'entree et 4 mots par banque :
   16 canaux x 16 produits = 256 multiplications-accumulations.
   Simulation Bambu + Verilator (-O3, periode 7 ns) : 189 849 cycles par tache (1,9 ms a 100 MHz),
   7,9 cycles par iteration, hors lecture de l'entree en DDR (5 808 mots). */
#define CW      (CIN / 4)               /* mots de 4 canaux par pixel           */
#define CH      (CW / 2)                /* mots par moitie (pairs / impairs)    */
#define X_MOTS  (IT * IT * CW)          /* 5808 mots d'entree par tache            */
#define CA      80                      /* canaux de conv2 gardes par l'accelerateur */
#define NBQ     16                      /* banques = canaux en parallele             */
#define NB_ACC  1
#define LISTE_ACCEL conv2_fpga_0
#define NG      (CA / NBQ)              /* groupes de NBQ canaux                            */
#define BH_MOTS (NG * 25 * CH)          /* mots par demi-banque (3200 en v2, 3000 en v3)    */
#define W_MOTS  (CA * 25 * CW)          /* mots de poids par accelerateur                   */

#if AVEC_FPGA
#if (CA % TO) || (NB_ACC * CA > CIN) || (CA % NBQ)
#error "accelerateur : CA multiple de TO et de NBQ, NB_ACC x CA <= CIN"
#endif
struct param_v2  { int charger_poids; int x[X_MOTS]; int w[W_MOTS]; };
struct result_v2 { int acc[CA * OT * OT]; };

#define OCT(v, n) ((signed char)((v) >> (8 * (n))))
#define DOT4(a, b) (OCT(a, 0) * OCT(b, 0) + OCT(a, 1) * OCT(b, 1) + OCT(a, 2) * OCT(b, 2) + OCT(a, 3) * OCT(b, 3))
#define D4(A0, A1, B0, B1, E, O, W) (DOT4(A0, E[W]) + DOT4(A1, E[W + 1]) + DOT4(B0, O[W]) + DOT4(B1, O[W + 1]))

static int xe3[X_MOTS / 2], xo3[X_MOTS / 2];
#define MEM_BANQUE(b) static int pe##b[BH_MOTS], po##b[BH_MOTS];
MEM_BANQUE(0) MEM_BANQUE(1) MEM_BANQUE(2) MEM_BANQUE(3) MEM_BANQUE(4) MEM_BANQUE(5) MEM_BANQUE(6) MEM_BANQUE(7)
MEM_BANQUE(8) MEM_BANQUE(9) MEM_BANQUE(10) MEM_BANQUE(11) MEM_BANQUE(12) MEM_BANQUE(13) MEM_BANQUE(14) MEM_BANQUE(15)
#define CHARGE(b) pe##b[d] = param->w[s + (b) * 25 * CW]; po##b[d] = param->w[s + (b) * 25 * CW + 1];
#define ACCU(b) s##b += D4(a0, a1, b0, b1, pe##b, po##b, wi);
#define RANGE_ACC(b) result->acc[k + (b) * OT * OT] = s##b;
void conv2_fpga_0(struct param_v2 *param, struct result_v2 *result) {
    int i, j, k, c, px, oy, ox, ky, kx;
    for (i = 0; i < X_MOTS / 2; i++) { xe3[i] = param->x[2 * i]; xo3[i] = param->x[2 * i + 1]; }
    if (param->charger_poids)
        for (j = 0; j < NG; j++)
            for (i = 0; i < 25 * CH; i++) {
                int d = j * 25 * CH + i, s = (j * NBQ) * 25 * CW + 2 * i;
                CHARGE(0) CHARGE(1) CHARGE(2) CHARGE(3) CHARGE(4) CHARGE(5) CHARGE(6) CHARGE(7)
                CHARGE(8) CHARGE(9) CHARGE(10) CHARGE(11) CHARGE(12) CHARGE(13) CHARGE(14) CHARGE(15)
            }
    for (px = 0; px < OT * OT; px++) {
        oy = px >> 2; ox = px & 3;
        for (j = 0; j < NG; j++) {
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
            int s8 = 0, s9 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0, s14 = 0, s15 = 0;
            int wi = j * 25 * CH;
            for (ky = 0; ky < 5; ky++)
                for (kx = 0; kx < 5; kx++) {
                    int xi = ((2 * oy + ky) * IT + 2 * ox + kx) * CH;
                    for (c = 0; c < CH; c += 2) {
                        int a0 = xe3[xi + c], a1 = xe3[xi + c + 1];
                        int b0 = xo3[xi + c], b1 = xo3[xi + c + 1];
                        ACCU(0) ACCU(1) ACCU(2) ACCU(3) ACCU(4) ACCU(5) ACCU(6) ACCU(7)
                        ACCU(8) ACCU(9) ACCU(10) ACCU(11) ACCU(12) ACCU(13) ACCU(14) ACCU(15)
                        wi += 2;
                    }
                }
            k = (j * NBQ) * OT * OT + px;
            RANGE_ACC(0) RANGE_ACC(1) RANGE_ACC(2) RANGE_ACC(3) RANGE_ACC(4) RANGE_ACC(5) RANGE_ACC(6) RANGE_ACC(7)
            RANGE_ACC(8) RANGE_ACC(9) RANGE_ACC(10) RANGE_ACC(11) RANGE_ACC(12) RANGE_ACC(13) RANGE_ACC(14) RANGE_ACC(15)
        }
    }
}
#endif /* AVEC_FPGA */

#ifndef LOCOD_FPGA
/* ======================= Partie CPU ======================= */

/* ---- Noyaux flottants de l'export Aidge / Acetone (noyaux_ga.h) ---- */
/*@@NOYAUX@@*/

/* ---- Lecture d'image ---- */
/*@@IMAGE@@*/

/* ---- Donnees generees (poids, echelles, image de test, sorties attendues) ---- */
/*@@DONNEES@@*/

#ifndef NB_TRAVAILLEURS
#define NB_TRAVAILLEURS 2          /* fils CPU qui calculent des tuiles int8 en meme temps que le FPGA */
#endif

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* ------------------------------------------------------------------------- */
/* Tuile int8 sur le CPU : meme calcul que l'accelerateur (resultat identique) */
/* Format HWC : pour chaque pixel, les CIN canaux sont contigus. Pour un pixel de sortie et une  */
/* position (ky, kx) du noyau, le produit scalaire porte sur CIN octets contigus de l'entree et */
/* CIN octets contigus des poids : produits int8 x int8 par 8 (vmull_s8 / vmlal_s8, 2 produits  */
/* par voie int16, sans debordement car |a|, |w| <= 127), puis somme par paires en int32         */
/* (vpadal_s16). Bloc de 4 canaux x 2 pixels = 8 accumulateurs.                                  */
/* x : coin de la tuile dans ah [P_][P_][CIN] ; w : [TO][25][CIN] ; acc : [TO][OT][OT]           */
/* ------------------------------------------------------------------------- */
static void tuile_cpu(const signed char *x, int P_, const signed char *w, int *acc)
{
    int off[25], o, p, k, j;
    for (k = 0; k < 25; k++) off[k] = ((k / 5) * P_ + k % 5) * CIN;
    for (o = 0; o < TO; o += 4)
        for (p = 0; p < OT * OT; p += 2) {
            const signed char *xa = x + ((2 * (p / OT)) * P_ + 2 * (p % OT)) * CIN;   /* pixel p   */
            const signed char *xb = xa + 2 * CIN;                                     /* pixel p+1 */
            const signed char *wo = w + (size_t)o * 25 * CIN;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            int32x4_t s0a = vdupq_n_s32(0), s0b = s0a, s1a = s0a, s1b = s0a, s2a = s0a, s2b = s0a, s3a = s0a, s3b = s0a;
            for (k = 0; k < 25; k++) {
                const signed char *pa = xa + off[k], *pb = xb + off[k], *pw = wo + k * CIN;
                int c;
                for (c = 0; c < CIN; c += 16) {
                    int8x16_t va = vld1q_s8(pa + c), vb = vld1q_s8(pb + c), wv;
                    int16x8_t t;
#define PRODUIT(J, SA, SB) wv = vld1q_s8(pw + (J) * 25 * CIN + c);                                     \
                    t = vmull_s8(vget_low_s8(wv), vget_low_s8(va)); t = vmlal_s8(t, vget_high_s8(wv), vget_high_s8(va)); \
                    SA = vpadalq_s16(SA, t);                                                              \
                    t = vmull_s8(vget_low_s8(wv), vget_low_s8(vb)); t = vmlal_s8(t, vget_high_s8(wv), vget_high_s8(vb)); \
                    SB = vpadalq_s16(SB, t);
                    PRODUIT(0, s0a, s0b) PRODUIT(1, s1a, s1b) PRODUIT(2, s2a, s2b) PRODUIT(3, s3a, s3b)
#undef PRODUIT
                }
            }
#define SOMME(S) ({ int32x2_t r_ = vadd_s32(vget_low_s32(S), vget_high_s32(S)); vget_lane_s32(vpadd_s32(r_, r_), 0); })
            acc[(o + 0) * OT * OT + p] = SOMME(s0a); acc[(o + 0) * OT * OT + p + 1] = SOMME(s0b);
            acc[(o + 1) * OT * OT + p] = SOMME(s1a); acc[(o + 1) * OT * OT + p + 1] = SOMME(s1b);
            acc[(o + 2) * OT * OT + p] = SOMME(s2a); acc[(o + 2) * OT * OT + p + 1] = SOMME(s2b);
            acc[(o + 3) * OT * OT + p] = SOMME(s3a); acc[(o + 3) * OT * OT + p + 1] = SOMME(s3b);
#undef SOMME
            (void)j;
#else
            for (j = 0; j < 4; j++) {
                int sa = 0, sb = 0, c;
                for (k = 0; k < 25; k++) {
                    const signed char *pa = xa + off[k], *pb = xb + off[k], *pw = wo + ((size_t)j * 25 + k) * CIN;
                    for (c = 0; c < CIN; c++) { sa += pw[c] * pa[c]; sb += pw[c] * pb[c]; }
                }
                acc[(o + j) * OT * OT + p] = sa; acc[(o + j) * OT * OT + p + 1] = sb;
            }
#endif
        }
}

/* Poids int8 reordonnes pour le CPU : [cpad][CIN][25] -> [cpad][25][CIN] */
static signed char *vers_hwc(const signed char *w, int cpad) {
    signed char *r = (signed char *)malloc((size_t)cpad * 25 * CIN + 64);
    int o, ci, k;
    if (!r) { printf("memoire insuffisante\n"); exit(1); }
    for (o = 0; o < cpad; o++)
        for (ci = 0; ci < CIN; ci++)
            for (k = 0; k < 25; k++)
                r[((size_t)o * 25 + k) * CIN + ci] = w[((size_t)o * CIN + ci) * 25 + k];
    return r;
}

/* ------------------------------------------------------------------------- */
/* conv0 en entiers : pixels 0..255 (int16) x poids int16 (une echelle par canal), somme int32  */
/* exacte, puis z = (float)acc * S0C[c] + B0[c]. Bloc de 4 canaux x 8 pixels en registres pour  */
/* toute la somme (3 canaux x 5 x 5) : aucune relecture des sorties.                            */
/* ------------------------------------------------------------------------- */
#define C0_H 64                       /* image 64x64, sortie 32x32 */
#define C0_P (C0_H + 4)               /* largeur bordee */
typedef struct { const short *xp; float *z; int c0, c1; } conv0_args_t;

static void conv0_tache(void *arg)
{
    const conv0_args_t *a = (const conv0_args_t *)arg;
    int c, m, n, i, h, q, j;
    for (c = a->c0; c < a->c1; c += 4)
        for (m = 0; m < 32; m++)
            for (n = 0; n < 32; n += 8) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
                int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
                for (i = 0; i < 3; i++)
                    for (h = 0; h < 5; h++) {
                        const short *xr = a->xp + ((size_t)i * C0_P + 2 * m + h) * C0_P + 2 * n;
                        const short *wr = W0Q16 + ((size_t)c * 3 + i) * 25 + h * 5;
                        /* poids q = 0..3 dans w*, q = 4 dans la voie 3 de v* (lecture decalee de 1) */
                        int16x4_t w0 = vld1_s16(wr),          v0 = vld1_s16(wr + 1);
                        int16x4_t w1 = vld1_s16(wr + 75),     v1 = vld1_s16(wr + 76);
                        int16x4_t w2 = vld1_s16(wr + 150),    v2 = vld1_s16(wr + 151);
                        int16x4_t w3 = vld1_s16(wr + 225),    v3 = vld1_s16(wr + 226);
                        int16x8_t x;
#define TAP(Q, W0, W1, W2, W3, L) x = vld2q_s16(xr + (Q)).val[0];                                      \
                        a0 = vmlal_lane_s16(a0, vget_low_s16(x), W0, L); b0 = vmlal_lane_s16(b0, vget_high_s16(x), W0, L); \
                        a1 = vmlal_lane_s16(a1, vget_low_s16(x), W1, L); b1 = vmlal_lane_s16(b1, vget_high_s16(x), W1, L); \
                        a2 = vmlal_lane_s16(a2, vget_low_s16(x), W2, L); b2 = vmlal_lane_s16(b2, vget_high_s16(x), W2, L); \
                        a3 = vmlal_lane_s16(a3, vget_low_s16(x), W3, L); b3 = vmlal_lane_s16(b3, vget_high_s16(x), W3, L);
                        TAP(0, w0, w1, w2, w3, 0) TAP(1, w0, w1, w2, w3, 1) TAP(2, w0, w1, w2, w3, 2)
                        TAP(3, w0, w1, w2, w3, 3) TAP(4, v0, v1, v2, v3, 3)
#undef TAP
                    }
#define RANGE(J, A, B) {                                                                               \
                    float *zr = a->z + ((size_t)(c + J) * 32 + m) * 32 + n;                            \
                    float32x4_t s_ = vdupq_n_f32(S0C[c + J]), b_ = vdupq_n_f32(B0[c + J]);              \
                    vst1q_f32(zr, vaddq_f32(vmulq_f32(vcvtq_f32_s32(A), s_), b_));                       \
                    vst1q_f32(zr + 4, vaddq_f32(vmulq_f32(vcvtq_f32_s32(B), s_), b_)); }
                RANGE(0, a0, b0) RANGE(1, a1, b1) RANGE(2, a2, b2) RANGE(3, a3, b3)
#undef RANGE
                (void)q; (void)j;
#else
                for (j = 0; j < 4; j++) {
                    int nn;
                    for (nn = 0; nn < 8; nn++) {
                        int s = 0;
                        for (i = 0; i < 3; i++)
                            for (h = 0; h < 5; h++)
                                for (q = 0; q < 5; q++)
                                    s += W0Q16[((size_t)(c + j) * 3 + i) * 25 + h * 5 + q] *
                                         a->xp[((size_t)i * C0_P + 2 * m + h) * C0_P + 2 * (n + nn) + q];
                        a->z[((size_t)(c + j) * 32 + m) * 32 + n + nn] = (float)s * S0C[c + j] + B0[c + j];
                    }
                }
#endif
            }
}

/* px : image 3x64x64 en entiers 0..255 */
static void conv0_int16(const unsigned char *px, float *z)
{
    static short xp[3 * C0_P * C0_P + 32];
    conv0_args_t a[NB_THREADS];
    int t, i, r, cc, n = noyaux_nb_fils, blocs = CIN / 4;
    memset(xp, 0, sizeof(xp));
    for (i = 0; i < 3; i++)
        for (r = 0; r < C0_H; r++)
            for (cc = 0; cc < C0_H; cc++)
                xp[((size_t)i * C0_P + r + 2) * C0_P + cc + 2] = px[((size_t)i * C0_H + r) * C0_H + cc];
    if (n > NB_THREADS) n = NB_THREADS;
    if (n < 1) n = 1;
    for (t = 0; t < n; t++) {
        a[t].xp = xp; a[t].z = z;
        a[t].c0 = 4 * (blocs * t / n); a[t].c1 = 4 * (blocs * (t + 1) / n);
    }
    noyau_parallele(conv0_tache, a, sizeof(conv0_args_t), n);
}

/* ------------------------------------------------------------------------- */
/* Convolution int8 d'une couche : taches reparties entre FPGA et CPU          */
/* ------------------------------------------------------------------------- */
#if AVEC_FPGA
static struct param_v2  P[NB_ACC];
static struct result_v2 R[NB_ACC];
#endif

#ifdef SANS_LOCOD
static const int fpga_present = 0;          /* les "accelerateurs" sont des appels de fonction */
#else
static const int fpga_present = 1;
#endif

/* Ecriture directe dans la memoire partagee de l'accelerateur (vraie carte seulement) : seule l'entree
   de la tache (15,5 ko) est ecrite ; les poids restent dans l'accelerateur. accel_memory est la table
   interne de locod.c (meme definition). */
#if defined(TARGET_pynqz2) || defined(TARGET_ultra96) || defined(TARGET_enclustra)
#define ECRITURE_DIRECTE 1
typedef struct { int phy_addr; int param_len; int result_len; void *mem_ptr; } locod_memoire_t;
extern locod_memoire_t *accel_memory;
#endif

#if AVEC_FPGA
static void (*const ACCEL[NB_ACC])(struct param_v2 *, struct result_v2 *) = { LISTE_ACCEL };
#endif

enum { MODE_CPU = 0, MODE_FPGA = 1, MODE_MIXTE = 2 };

static int nb_travailleurs = NB_TRAVAILLEURS;   /* fils CPU pour les tuiles (reglable pour les mesures) */

/* Mesures du chemin FPGA (fil principal) */
static double t_prep_fpga, t_attente_fpga;
/* Duree moyenne d'une tache (moyenne glissante), mesuree en marche : sert a la repartition */
static double duree_cpu, duree_fpga;            /* secondes par tache de CA canaux (CPU : par fil) */
static double somme_cpu, somme_fpga; static int nb_mes_cpu, nb_mes_fpga;   /* pour le diagnostic */
static void noter_duree(double *moy, double d) { *moy = (*moy == 0) ? d : 0.8 * *moy + 0.2 * d; }

/* Une couche est decoupee en taches rangees dans nlist listes. Tache t de la liste a :
   tuile spatiale s = t % nt2, groupes de 16 canaux g = gbase[a] + (t / nt2) * gpt[a] + i, i = 0..gpt[a]-1.
   Avec FPGA (conv2) : une liste par accelerateur (les canaux dont il garde les poids, taches de CA
   canaux, gpt = CA / TO), plus, si les accelerateurs ne couvrent pas tous les canaux (qualite 8 :
   80 sur 192), une liste reservee au CPU (taches de 16 canaux). Sans FPGA : une liste, taches de
   16 canaux. Le FPGA prend le debut de sa liste ; les fils CPU prennent d'abord leur liste, puis la
   fin de la liste FPGA la plus longue (sauf en mode FPGA seul, ou ils ne prennent que leur liste). */
#define NB_LISTES (NB_ACC + 1)
typedef struct {
    const signed char *ah; int P_;            /* entree HWC [P_][P_][CIN], bordee de 2 zeros */
    const signed char *wh;                    /* poids CPU [cpad][25][CIN] */
    int cout;
    const float *scale, *bias; float *z;      /* sortie z[cout][OH][OH] = acc * scale + bias */
    int OH, nt, nt2;
    int nlist, nfpga, ntaches;                /* listes, dont listes FPGA (les nfpga premieres) */
    int gpt[NB_LISTES], gbase[NB_LISTES];
    int debut[NB_LISTES], fin[NB_LISTES];
    int taches_cpu, taches_fpga, mode, nb_fils_cpu;   /* taches_* : en tuiles de 16 canaux */
    pthread_mutex_t verrou;
} couche_t;

/* Prepare les listes d'une couche (entree H x H, cpad canaux de sortie, completes a un multiple de TO) */
static void preparer_couche(couche_t *L, const signed char *ah, int H, const signed char *wh, int cout, int cpad,
                            const float *scale, const float *bias, float *z, int mode, int avec_fpga) {
    int a, g_fpga = avec_fpga ? NB_ACC * CA / TO : 0, g_reste = cpad / TO - g_fpga;
    L->ah = ah; L->P_ = H + 4; L->wh = wh; L->cout = cout;
    L->scale = scale; L->bias = bias; L->z = z; L->OH = H / 2; L->nt = L->OH / OT; L->nt2 = L->nt * L->nt;
    L->nfpga = avec_fpga ? NB_ACC : 0;
    for (a = 0; a < L->nfpga; a++) { L->gpt[a] = CA / TO; L->gbase[a] = a * (CA / TO); L->fin[a] = L->nt2; }
    L->nlist = L->nfpga;
    if (g_reste > 0) {
        L->gpt[L->nlist] = 1; L->gbase[L->nlist] = g_fpga; L->fin[L->nlist] = g_reste * L->nt2; L->nlist++;
    }
    L->ntaches = 0;
    for (a = 0; a < NB_LISTES; a++) {
        L->debut[a] = 0;
        if (a >= L->nlist) L->fin[a] = 0;
        L->ntaches += L->fin[a];
    }
    L->taches_cpu = L->taches_fpga = 0; L->mode = mode; L->nb_fils_cpu = 0;
}

static void tache_vers_gs(const couche_t *L, int a, int t, int *g0, int *s) {
    *s = t % L->nt2;
    *g0 = L->gbase[a] + (t / L->nt2) * L->gpt[a];
}

static void ranger(couche_t *L, int g, int s, const int *acc) {
    int ty = s / L->nt, tx = s % L->nt, o, oy, ox, OH = L->OH;
    for (o = 0; o < TO; o++) {
        int c = g * TO + o;
        if (c >= L->cout) break;            /* canaux de remplissage (conv6 : 275 -> 288) */
        for (oy = 0; oy < OT; oy++)
            for (ox = 0; ox < OT; ox++)
                L->z[(c * OH + ty * OT + oy) * OH + tx * OT + ox] =
                    (float)acc[(o * OT + oy) * OT + ox] * L->scale[c] + L->bias[c];
    }
}

/* Le CPU prend une tache : d'abord dans les listes CPU, puis la derniere tache de la liste FPGA la plus
   longue (en tuiles restantes). gpt_prec : taille (en tuiles) de la tache precedente, dont la duree
   sert a la repartition. Renvoie 0 s'il n'y a plus rien a prendre. */
static int prendre_fin(couche_t *L, int *a_out, int *t_out, double duree_precedente, int gpt_prec) {
    int a, best = -1, reste = 0;
    pthread_mutex_lock(&L->verrou);
    if (duree_precedente > 0 && gpt_prec > 0) {     /* ramenee a une tache de CA canaux */
        double dca = duree_precedente * (CA / TO) / gpt_prec;
        noter_duree(&duree_cpu, dca); somme_cpu += dca; nb_mes_cpu++;
    }
    for (a = L->nfpga; a < L->nlist && best < 0; a++)
        if (L->fin[a] > L->debut[a]) best = a;
    if (best < 0 && L->mode != MODE_FPGA)
        for (a = 0; a < L->nfpga; a++)
            if ((L->fin[a] - L->debut[a]) * L->gpt[a] > reste) { reste = (L->fin[a] - L->debut[a]) * L->gpt[a]; best = a; }
    if (best >= 0) { *a_out = best; *t_out = --L->fin[best]; L->taches_cpu += L->gpt[best]; }
    pthread_mutex_unlock(&L->verrou);
    return best >= 0;
}
/* Le FPGA prend la premiere tache de sa liste. En mode mixte, il la refuse si les fils CPU
   finiraient tout le reste avant lui : sinon le CPU attendrait la derniere tache du FPGA. */
static int prendre_debut(couche_t *L, int a, int *t_out) {
    int ok, j;
    double reste = 0;
    pthread_mutex_lock(&L->verrou);
    ok = L->debut[a] < L->fin[a];
    if (ok && L->mode == MODE_MIXTE && L->nb_fils_cpu > 0 && duree_cpu > 0 && duree_fpga > 0) {
        for (j = 0; j < L->nlist; j++) reste += (double)(L->fin[j] - L->debut[j]) * L->gpt[j] / (CA / TO);
        if ((reste - 1) * duree_cpu / L->nb_fils_cpu < duree_fpga) ok = 0;
    }
    if (ok) { *t_out = L->debut[a]++; L->taches_fpga += L->gpt[a]; }
    pthread_mutex_unlock(&L->verrou);
    return ok;
}

/* Une tache CPU : gpt tuiles de 16 canaux sur la meme tuile spatiale */
static void tache_cpu(couche_t *L, int a, int t, int *acc) {
    int g0, s, i;
    const signed char *x;
    tache_vers_gs(L, a, t, &g0, &s);
    x = L->ah + ((size_t)(2 * OT * (s / L->nt)) * L->P_ + 2 * OT * (s % L->nt)) * CIN;
    for (i = 0; i < L->gpt[a]; i++) {
        tuile_cpu(x, L->P_, L->wh + (size_t)(g0 + i) * TO * 25 * CIN, acc);
        ranger(L, g0 + i, s, acc);
    }
}

static void *travailleur_cpu(void *arg) {
    couche_t *L = (couche_t *)arg;
    int acc[TO * OT * OT], a = 0, t, gp = 0;
    double d = 0;
    /* priorite plus basse (nice 10) quand le FPGA travaille aussi : le fil qui le pilote reprend la
       main des qu'un accelerateur a fini, au lieu d'attendre qu'un coeur se libere */
    if (L->mode == MODE_MIXTE && L->nfpga > 0)
        setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 10);
    while (prendre_fin(L, &a, &t, d, gp)) {
        double t0 = now_s();
        tache_cpu(L, a, t, acc);
        gp = L->gpt[a];
        d = now_s() - t0;
    }
    return NULL;
}

#if AVEC_FPGA
/* Prepare la tache t (tuile spatiale) et lance l'accelerateur a (conv2). L'entree est recopiee du
   tampon HWC : 11 lignes de 11 pixels x CIN canaux, contigues. */
static double t_lance[NB_ACC];
static void lancer_fpga(couche_t *L, int a, int t) {
    int g0, s, row;
    signed char *xb = (signed char *)P[a].x;
    double t0 = now_s();
    t_lance[a] = t0;
    tache_vers_gs(L, a, t, &g0, &s);
    for (row = 0; row < IT; row++)
        memcpy(xb + (size_t)row * IT * CIN,
               L->ah + ((size_t)(2 * OT * (s / L->nt) + row) * L->P_ + 2 * OT * (s % L->nt)) * CIN, IT * CIN);
    P[a].charger_poids = 0;
    if (!fpga_present) {                  /* PC : la fonction de l'accelerateur, ici */
        ACCEL[a](&P[a], &R[a]);
        t_prep_fpga += now_s() - t0;
        return;
    }
#ifndef SANS_LOCOD
#ifdef ECRITURE_DIRECTE
    {
        struct param_v2 *dst = (struct param_v2 *)accel_memory[a].mem_ptr;
        memcpy(dst->x, P[a].x, sizeof(P[a].x));
        dst->charger_poids = 0;
    }
#else
    cp_param_and_result_to_accel_memory(&P[a], &R[a], a);
#endif
    t_prep_fpga += now_s() - t0;
    start_accelerator(a);
#endif
}
/* Attente d'un accelerateur. wait_accelerator() de LoCod interroge le registre d'etat en boucle
   avec usleep(1) : pour un fil temps reel, chaque usleep dure vraiment ~1 us et le fil occupait un
   coeur entier a attendre. On dort donc d'abord jusqu'a ~85 % de la duree attendue d'une tache
   (moyenne mesuree), puis seulement on interroge. */
static void attendre_fpga(int a) {
    double t0 = now_s();
#ifndef SANS_LOCOD
    if (fpga_present) {
        double reste = t_lance[a] + 0.85 * duree_fpga - t0;
        if (duree_fpga > 0 && reste > 0.0002) usleep((useconds_t)(reste * 1e6));
        wait_accelerator(&R[a], a);
    }
#endif
    t_attente_fpga += now_s() - t0;
    if (fpga_present) {
        double d = now_s() - t_lance[a];
        noter_duree(&duree_fpga, d); somme_fpga += d; nb_mes_fpga++;
    }
}
static void ranger_fpga(couche_t *L, int a, int t) {
    int g0, s, i;
    tache_vers_gs(L, a, t, &g0, &s);
    for (i = 0; i < CA / TO; i++) ranger(L, g0 + i, s, R[a].acc + i * TO * OT * OT);
}
#endif /* AVEC_FPGA */

/* fpga_ok : la couche peut aller sur le FPGA (conv2, dont les poids sont dans les accelerateurs) */
static void conv_int8(const signed char *ah, int H, const signed char *wh, int cout, int cpad,
                      const float *scale, const float *bias, float *z, int mode, int fpga_ok,
                      int *nb_cpu, int *nb_fpga)
{
    static couche_t L;
    pthread_t th[NB_TRAVAILLEURS];
    int a, t, nth = 0, actif[NB_ACC], tache[NB_ACC], ntr = nb_travailleurs;
    int avec_fpga = AVEC_FPGA && fpga_ok && mode != MODE_CPU;
    int fils_cpu;
    preparer_couche(&L, ah, H, wh, cout, cpad, scale, bias, z, mode, avec_fpga);
    fils_cpu = !(avec_fpga && mode == MODE_FPGA) || L.nlist > L.nfpga;   /* FPGA seul : le CPU fait sa liste */
    pthread_mutex_init(&L.verrou, NULL);
    if (ntr > NB_TRAVAILLEURS) ntr = NB_TRAVAILLEURS;

    if (fils_cpu)                               /* fils CPU : taches prises par la fin */
        for (nth = 0; nth < ntr; nth++)
            if (pthread_create(&th[nth], NULL, travailleur_cpu, &L) != 0) break;
    L.nb_fils_cpu = nth;
    if (nth == 0 && fils_cpu && !avec_fpga) travailleur_cpu(&L);   /* pas de fil : ici */

#if AVEC_FPGA
    if (avec_fpga) {                            /* FPGA : taches prises par le debut */
        for (a = 0; a < NB_ACC; a++) {
            actif[a] = prendre_debut(&L, a, &tache[a]);
            if (actif[a]) lancer_fpga(&L, a, tache[a]);
        }
        for (;;) {
            int encore = 0;
            for (a = 0; a < NB_ACC; a++) {
                if (!actif[a]) continue;
                attendre_fpga(a);
                ranger_fpga(&L, a, tache[a]);
                actif[a] = prendre_debut(&L, a, &tache[a]);
                if (actif[a]) { lancer_fpga(&L, a, tache[a]); encore = 1; }
            }
            if (!encore) break;
        }
        if (nth == 0 && fils_cpu) travailleur_cpu(&L);   /* pas de fil : le reste, ici */
    }
#else
    (void)actif; (void)tache; (void)a;
#endif
    for (t = 0; t < nth; t++) pthread_join(th[t], NULL);
    pthread_mutex_destroy(&L.verrou);
    *nb_cpu += L.taches_cpu; *nb_fpga += L.taches_fpga;   /* en tuiles de 16 canaux */
}

#if AVEC_FPGA
/* Banc d'essai du FPGA (taches de conv2) : temps d'une tache avec un seul accelerateur, puis temps
   de NB_ACC taches lancees ensemble (genent-ils sur le port DDR partage ?). */
static void banc_fpga(double *t_un, double *t_deux) {
    static signed char zero[36 * 36 * CIN + 64];
    static float z[CIN * 16 * 16];
    static couche_t L;
    int i, a, n = 8;
    double t0;
    memset(&L, 0, sizeof(L));
    preparer_couche(&L, zero, 32, NULL, CIN, CIN, SC2, B2, z, MODE_FPGA, 1);
    t0 = now_s();
    for (i = 0; i < n; i++) { lancer_fpga(&L, 0, i); attendre_fpga(0); }
    *t_un = (now_s() - t0) / n;
    t0 = now_s();
    for (i = 0; i < n; i++) {
        for (a = 0; a < NB_ACC; a++) lancer_fpga(&L, a, i);
        for (a = 0; a < NB_ACC; a++) attendre_fpga(a);
    }
    *t_deux = (now_s() - t0) / n;
}
#endif /* AVEC_FPGA */

/* GDN + quantification fusionnes (chemin int8) : a = arrondi(x / sqrt(beta + sum gamma x^2) / s_a),
   ecrit directement au format HWC. 1/sqrt est calcule par l'estimation NEON (vrsqrte) affinee par
   2 iterations de Newton (precision proche du float32) : plus de racine ni de division exactes,
   inutiles ici puisque le resultat est arrondi a l'entier. Le chemin flottant (A) garde le GDN exact.
   Blocs de 16 pixels : les entrees du bloc sont d'abord recopiees cote a cote (xb) avec leurs carres
   (x2), 2 x 8 ko qui restent ensemble dans le cache L1 (les canaux sont distants de 4 ko en memoire
   et se chassaient du cache). 4 accumulateurs nommes (gardes dans les registres). */
#define ARRONDI_MAGIQUE 12582912.0f
#define GQ_BLOC 16
static double t_gdn_acc, t_quant_acc;           /* cumules (diagnostic) */
static double t_gq_copie[NB_THREADS], t_gq_csr[NB_THREADS], t_gq_fin[NB_THREADS];  /* detail par fil */
typedef struct { const float *z; int H, k; signed char *ah; int p0, p1, fil; } gdnq_args_t;

static void gdnq_tache(void *arg)
{
    const gdnq_args_t *a = (const gdnq_args_t *)arg;
    static __thread float x2[CIN * GQ_BLOC] __attribute__((aligned(16)));
    static __thread float xb[CIN * GQ_BLOC] __attribute__((aligned(16)));
    static __thread signed char qb[GQ_BLOC * CIN];
    const int H = a->H, HW = H * H, P_ = H + 4, k = a->k;
    const int *row = GDN_ROW[k]; const unsigned short *col = GDN_COL[k];
    const float *val = GDN_VAL[k], *beta = GDN_BETA[k], *inv = INV_S + k * CIN;
    double tc = 0, ts = 0, tf = 0, t0;
    int p, c, i, kk, n;
    for (p = a->p0; p < a->p1; p += GQ_BLOC) {
        int np = (a->p1 - p) < GQ_BLOC ? (a->p1 - p) : GQ_BLOC;
        t0 = now_s();
        for (i = 0; i < CIN; ++i) {                       /* copie du bloc et carres */
            const float *src = a->z + (size_t)i * HW + p;
            float *d = xb + i * GQ_BLOC, *d2 = x2 + i * GQ_BLOC;
            for (n = 0; n < np; ++n) { float v = src[n]; d[n] = v; d2[n] = v * v; }
        }
        tc += now_s() - t0; t0 = now_s();
        for (c = 0; c < CIN; ++c) {
            const float *xc = xb + c * GQ_BLOC;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            if (np == GQ_BLOC) {
                float32x4_t s0 = vdupq_n_f32(beta[c]), s1 = s0, s2 = s0, s3 = s0;
                const float32x4_t m = vdupq_n_f32(ARRONDI_MAGIQUE), lo = vdupq_n_f32(-127.0f), hi = vdupq_n_f32(127.0f);
                const float32x4_t sc = vdupq_n_f32(inv[c]);
                float32x4_t v0, v1, v2, v3, e0, e1, e2, e3;
                int8_t q8[GQ_BLOC];
                for (kk = row[c]; kk < row[c + 1]; ++kk) {
                    const float *xi = x2 + col[kk] * GQ_BLOC;
                    const float32x4_t g = vld1q_dup_f32(&val[kk]);
                    float32x4_t l0 = vld1q_f32(xi), l1 = vld1q_f32(xi + 4), l2 = vld1q_f32(xi + 8), l3 = vld1q_f32(xi + 12);
                    s0 = vmlaq_f32(s0, l0, g); s1 = vmlaq_f32(s1, l1, g);
                    s2 = vmlaq_f32(s2, l2, g); s3 = vmlaq_f32(s3, l3, g);
                }
                e0 = vrsqrteq_f32(s0); e1 = vrsqrteq_f32(s1); e2 = vrsqrteq_f32(s2); e3 = vrsqrteq_f32(s3);
                e0 = vmulq_f32(e0, vrsqrtsq_f32(vmulq_f32(s0, e0), e0)); e1 = vmulq_f32(e1, vrsqrtsq_f32(vmulq_f32(s1, e1), e1));
                e2 = vmulq_f32(e2, vrsqrtsq_f32(vmulq_f32(s2, e2), e2)); e3 = vmulq_f32(e3, vrsqrtsq_f32(vmulq_f32(s3, e3), e3));
                e0 = vmulq_f32(e0, vrsqrtsq_f32(vmulq_f32(s0, e0), e0)); e1 = vmulq_f32(e1, vrsqrtsq_f32(vmulq_f32(s1, e1), e1));
                e2 = vmulq_f32(e2, vrsqrtsq_f32(vmulq_f32(s2, e2), e2)); e3 = vmulq_f32(e3, vrsqrtsq_f32(vmulq_f32(s3, e3), e3));
                v0 = vmulq_f32(vmulq_f32(vld1q_f32(xc), e0), sc);      v1 = vmulq_f32(vmulq_f32(vld1q_f32(xc + 4), e1), sc);
                v2 = vmulq_f32(vmulq_f32(vld1q_f32(xc + 8), e2), sc);  v3 = vmulq_f32(vmulq_f32(vld1q_f32(xc + 12), e3), sc);
                v0 = vminq_f32(vmaxq_f32(vsubq_f32(vaddq_f32(v0, m), m), lo), hi);
                v1 = vminq_f32(vmaxq_f32(vsubq_f32(vaddq_f32(v1, m), m), lo), hi);
                v2 = vminq_f32(vmaxq_f32(vsubq_f32(vaddq_f32(v2, m), m), lo), hi);
                v3 = vminq_f32(vmaxq_f32(vsubq_f32(vaddq_f32(v3, m), m), lo), hi);
                vst1_s8(q8,     vmovn_s16(vcombine_s16(vmovn_s32(vcvtq_s32_f32(v0)), vmovn_s32(vcvtq_s32_f32(v1)))));
                vst1_s8(q8 + 8, vmovn_s16(vcombine_s16(vmovn_s32(vcvtq_s32_f32(v2)), vmovn_s32(vcvtq_s32_f32(v3)))));
                for (n = 0; n < GQ_BLOC; ++n) qb[n * CIN + c] = q8[n];
                continue;
            }
#endif
            {
                float sm[GQ_BLOC];
                for (n = 0; n < np; ++n) sm[n] = beta[c];
                for (kk = row[c]; kk < row[c + 1]; ++kk) {
                    const float *xi = x2 + col[kk] * GQ_BLOC;
                    const float g = val[kk];
                    for (n = 0; n < np; ++n) sm[n] += xi[n] * g;
                }
                for (n = 0; n < np; ++n) {
                    float v = xc[n] * (1.0f / sqrtf(sm[n])) * inv[c];
                    v = (v + ARRONDI_MAGIQUE) - ARRONDI_MAGIQUE;
                    if (v > 127.0f) v = 127.0f; else if (v < -127.0f) v = -127.0f;
                    qb[n * CIN + c] = (signed char)v;
                }
            }
        }
        ts += now_s() - t0; t0 = now_s();
        for (n = 0; n < np; ++n) {                       /* pixel p+n -> position HWC bordee */
            int y = (p + n) / H, x = (p + n) % H;
            memcpy(a->ah + ((size_t)(y + 2) * P_ + x + 2) * CIN, qb + n * CIN, CIN);
        }
        tf += now_s() - t0;
    }
    t_gq_copie[a->fil] += tc; t_gq_csr[a->fil] += ts; t_gq_fin[a->fil] += tf;
}

static void gdn_quant_rapide(const float *z, int H, int k, signed char *ah) {
    gdnq_args_t a[NB_THREADS];
    int t, n = noyaux_nb_fils, HW = H * H, P_ = H + 4, blocs = (HW + GQ_BLOC - 1) / GQ_BLOC;
    double t0 = now_s();
    memset(ah, 0, (size_t)P_ * P_ * CIN);                  /* bords a zero */
    if (n > NB_THREADS) n = NB_THREADS;
    if (n < 1) n = 1;
    if (n > blocs) n = blocs;
    for (t = 0; t < n; ++t) {
        a[t].z = z; a[t].H = H; a[t].k = k; a[t].ah = ah; a[t].fil = t;
        a[t].p0 = GQ_BLOC * (blocs * t / n);
        a[t].p1 = GQ_BLOC * (blocs * (t + 1) / n);
        if (a[t].p1 > HW) a[t].p1 = HW;
    }
    noyau_parallele(gdnq_tache, a, sizeof(gdnq_args_t), n);
    t_gdn_acc += now_s() - t0;                            /* GDN et quantification ensemble */
}

/* Version exacte : GDN exact (noyau gdn_f32, racine et division exactes) puis quantification. */
static void gdn_quant_exact(const float *z, int H, int k, signed char *ah) {
    static float tmp[CIN * 32 * 32];
    int c, y, x, HW = H * H, P_ = H + 4;
    const float *inv = INV_S + k * CIN;
    double t0 = now_s();
    gdn_f32(z, CIN, HW, GDN_ROW[k], GDN_COL[k], GDN_VAL[k], GDN_BETA[k], tmp);
    memset(ah, 0, (size_t)P_ * P_ * CIN);
    for (y = 0; y < H; y++)
        for (x = 0; x < H; x++) {
            signed char *d = ah + ((size_t)(y + 2) * P_ + x + 2) * CIN;
            const float *src = tmp + (size_t)y * H + x;
            for (c = 0; c < CIN; c++) {
                float v = src[(size_t)c * HW] * inv[c];
                v = (v + ARRONDI_MAGIQUE) - ARRONDI_MAGIQUE;
                if (v > 127.0f) v = 127.0f; else if (v < -127.0f) v = -127.0f;
                d[c] = (signed char)v;
            }
        }
    t_gdn_acc += now_s() - t0;
}

/* Choix automatique au demarrage : la plus rapide des deux versions sur la machine (mesure sur la
   couche la plus grosse). Le choix est fait une fois, avant tout encodage : B, C et D utilisent
   la meme version, donc restent identiques bit a bit. */
static void (*gdn_quant)(const float *, int, int, signed char *) = gdn_quant_exact;
static double t_gdnq_rapide, t_gdnq_exact;
static void choisir_gdn_quant(void) {
    static float z[CIN * 32 * 32];
    static signed char ah[36 * 36 * CIN + 64];
    int i, r;
    double t;
    for (i = 0; i < CIN * 32 * 32; i++) z[i] = (float)((i * 37) % 101 - 50) * 0.01f;
    t_gdnq_rapide = t_gdnq_exact = 1e9;
    for (r = 0; r < 3; r++) {
        t = now_s(); gdn_quant_rapide(z, 32, 0, ah); t = now_s() - t; if (t < t_gdnq_rapide) t_gdnq_rapide = t;
        t = now_s(); gdn_quant_exact(z, 32, 0, ah);  t = now_s() - t; if (t < t_gdnq_exact) t_gdnq_exact = t;
    }
    gdn_quant = t_gdnq_rapide < t_gdnq_exact ? gdn_quant_rapide : gdn_quant_exact;
}

typedef struct { double conv0_gdn, convs, couche[3], conv0, gdn, quant; int nb_cpu, nb_fpga; } temps_t;

/* Poids int8 au format HWC pour les tuiles CPU (reordonnes une fois au demarrage) */
static signed char *W2H, *W4H, *W6H;
/* Image en entiers 0..255 pour conv0 entier */
static unsigned char PX[3 * 64 * 64];

/* Codeur int8 (B, C ou D selon le mode) */
static void encoder_int8(const float *img, float *y, int mode, temps_t *T) {
    static float z0[CIN * 32 * 32], z2[CIN * 16 * 16], z4[CIN * 8 * 8];
    static signed char h1[36 * 36 * CIN + 64], h3[20 * 20 * CIN + 64], h5[12 * 12 * CIN + 64];
    double t = now_s();
    memset(T, 0, sizeof(*T));
    t_gdn_acc = t_quant_acc = 0;
    conv0_int16(PX, z0);                      /* conv0 en entiers (pixels 0..255, poids int16) */
    T->conv0 = now_s() - t;
    (void)img;
    gdn_quant(z0, 32, 0, h1);                              T->conv0_gdn += now_s() - t; t = now_s();
    conv_int8(h1, 32, W2H, CIN, CIN, SC2, B2, z2, mode, 1, &T->nb_cpu, &T->nb_fpga);
    T->couche[0] = now_s() - t;                                 T->convs += now_s() - t; t = now_s();
    gdn_quant(z2, 16, 1, h3);                              T->conv0_gdn += now_s() - t; t = now_s();
    conv_int8(h3, 16, W4H, CIN, CIN, SC4, B4, z4, mode, 0, &T->nb_cpu, &T->nb_fpga);
    T->couche[1] = now_s() - t;                                 T->convs += now_s() - t; t = now_s();
    gdn_quant(z4, 8, 2, h5);                               T->conv0_gdn += now_s() - t; t = now_s();
    conv_int8(h5, 8, W6H, NB_LATENTS, C6PAD, SC6, B6, y, mode, 0, &T->nb_cpu, &T->nb_fpga);
    T->couche[2] = now_s() - t;                                 T->convs += now_s() - t;
    T->gdn = t_gdn_acc; T->quant = t_quant_acc;
}

#if AVEC_FPGA
/* ------------------------------------------------------------------------- */
/* Mode flux (E) : plusieurs images a la chaine, le FPGA travaille en continu  */
/* Un fil dedie pilote les 2 accelerateurs : des que les activations h1 d'une image sont pretes,
   il enchaine ses taches conv2 (image la plus ancienne d'abord), puis passe a l'image suivante.
   Le fil principal enchaine, pour chaque image n :
     b. conv0 + GDN de l'image n+1 (pendant que le FPGA fait conv2 de l'image n),
     c. aide a finir conv2 de l'image n (2 fils CPU, taches prises par la fin),
     d. GDN + conv4 + GDN + conv6 de l'image n (pendant que le FPGA commence l'image n+1).
   Activations en double tampon (image paire / impaire). Le calcul de conv2 etant entier, chaque
   image donne exactement le meme resultat que les modes B, C et D. */
typedef struct {
    couche_t L;                  /* conv2 de l'image : 2 listes (une par accelerateur) de 16 taches */
    int publiee, faites, image;
} job_t;

static job_t jobs[2];
static pthread_mutex_t flux_m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t flux_c = PTHREAD_COND_INITIALIZER;
static int flux_fin;
static int flux_taches_fpga, flux_taches_cpu;
/* Taches de conv2 reservees au CPU dans chaque liste (variable d'environnement PART_CPU, fraction
   0..1 des taches de chaque image). 0 (defaut) : repartition entierement dynamique, le premier
   executant libre prend la tache suivante (FPGA par le debut, CPU par la fin). */
static int flux_reserve_cpu;

/* Plus ancienne image publiee dont la liste de l'accelerateur a contient encore des taches */
static job_t *choisir_job(int a, int *t_out) {
    job_t *best = NULL;
    int i, t;
    pthread_mutex_lock(&flux_m);
    for (i = 0; i < 2; i++)
        if (jobs[i].publiee && jobs[i].L.debut[a] < jobs[i].L.fin[a] - flux_reserve_cpu
            && (!best || jobs[i].image < best->image))
            best = &jobs[i];
    pthread_mutex_unlock(&flux_m);
    if (!best) return NULL;
    pthread_mutex_lock(&best->L.verrou);
    if (best->L.debut[a] < best->L.fin[a] - flux_reserve_cpu) { t = best->L.debut[a]++; best->L.taches_fpga += best->L.gpt[a]; }
    else t = -1;
    pthread_mutex_unlock(&best->L.verrou);
    if (t < 0) return NULL;
    *t_out = t;
    return best;
}
static int job_disponible(void) {                 /* appele sous flux_m */
    int i, a;
    for (i = 0; i < 2; i++)
        if (jobs[i].publiee)
            for (a = 0; a < NB_ACC; a++) if (jobs[i].L.debut[a] < jobs[i].L.fin[a] - flux_reserve_cpu) return 1;
    return 0;
}
static void tache_finie(job_t *j, int fpga, int tuiles) {
    pthread_mutex_lock(&flux_m);
    j->faites++;                                   /* en taches */
    if (fpga) flux_taches_fpga += tuiles; else flux_taches_cpu += tuiles;   /* en tuiles de 16 canaux */
    pthread_cond_broadcast(&flux_c);
    pthread_mutex_unlock(&flux_m);
}

static void *fil_fpga_flux(void *arg) {
    int actif[NB_ACC] = {0}, tache[NB_ACC], a;
    job_t *jt[NB_ACC] = {0};
    (void)arg;
    for (;;) {
        int n = 0;
        for (a = 0; a < NB_ACC; a++)
            if (!actif[a]) {
                jt[a] = choisir_job(a, &tache[a]);
                if (jt[a]) { lancer_fpga(&jt[a]->L, a, tache[a]); actif[a] = 1; }
            }
        for (a = 0; a < NB_ACC; a++) n += actif[a];
        if (n == 0) {                              /* rien a faire : attendre une image ou la fin */
            pthread_mutex_lock(&flux_m);
            while (!flux_fin && !job_disponible()) pthread_cond_wait(&flux_c, &flux_m);
            if (flux_fin && !job_disponible()) { pthread_mutex_unlock(&flux_m); break; }
            pthread_mutex_unlock(&flux_m);
            continue;
        }
        for (a = 0; a < NB_ACC; a++)
            if (actif[a]) {
                attendre_fpga(a);
                ranger_fpga(&jt[a]->L, a, tache[a]);
                actif[a] = 0;
                tache_finie(jt[a], 1, CA / TO);
            }
    }
    return NULL;
}

static void *aide_cpu_flux(void *arg) {
    job_t *j = (job_t *)arg;
    couche_t *L = &j->L;
    int acc[TO * OT * OT], a, t;
    while (prendre_fin(L, &a, &t, 0, 0)) {
        tache_cpu(L, a, t, acc);
        tache_finie(j, 0, L->gpt[a]);
    }
    return NULL;
}

static void publier_job(int image, const signed char *h1, float *z2) {
    job_t *j = &jobs[image & 1];
    couche_t *L = &j->L;
    pthread_mutex_lock(&flux_m);
    preparer_couche(L, h1, 32, W2H, CIN, CIN, SC2, B2, z2, MODE_MIXTE, 1);   /* le CPU aide (vol autorise) */
    j->faites = 0; j->image = image; j->publiee = 1;
    pthread_cond_broadcast(&flux_c);
    pthread_mutex_unlock(&flux_m);
}

/* Encode n images (pixels 0..255, 3x64x64 chacune) a la chaine ; y : n x (NB_LATENTS*16) */
static double encoder_flux(const unsigned char *const *px, int n, float *y, int *tf, int *tc) {
    static signed char h1[2][36 * 36 * CIN + 64], h3[20 * 20 * CIN + 64], h5[12 * 12 * CIN + 64];
    static float z0[CIN * 32 * 32], z2[2][CIN * 16 * 16], z4[CIN * 8 * 8];
    pthread_t th_fpga, th[NB_TRAVAILLEURS];
    pthread_attr_t at;
    struct sched_param sp;
    int i, k, nth, cpu_dummy = 0, fpga_dummy = 0;
    double t0 = now_s();

    memset(jobs, 0, sizeof(jobs));
    {
        const char *e = getenv("PART_CPU");
        double f = e ? atof(e) : 0.0;
        if (f < 0) f = 0;
        if (f > 1) f = 1;
        flux_reserve_cpu = (int)(f * 16 + 0.5);            /* 16 taches par liste FPGA */
    }
    pthread_mutex_init(&jobs[0].L.verrou, NULL); pthread_mutex_init(&jobs[1].L.verrou, NULL);
    flux_fin = 0; flux_taches_fpga = flux_taches_cpu = 0;
    /* fil FPGA en priorite temps reel si possible (root), sinon priorite normale */
    pthread_attr_init(&at);
    pthread_attr_setinheritsched(&at, PTHREAD_EXPLICIT_SCHED);
    pthread_attr_setschedpolicy(&at, SCHED_FIFO);
    sp.sched_priority = 10;
    pthread_attr_setschedparam(&at, &sp);
    if (pthread_create(&th_fpga, &at, fil_fpga_flux, NULL) != 0)
        pthread_create(&th_fpga, NULL, fil_fpga_flux, NULL);
    pthread_attr_destroy(&at);

    conv0_int16(px[0], z0);                                         /* image 0 : conv0 + GDN */
    gdn_quant(z0, 32, 0, h1[0]);
    publier_job(0, h1[0], z2[0]);
    for (i = 0; i < n; i++) {
        job_t *j = &jobs[i & 1];
        if (i + 1 < n) {                                            /* b. image suivante */
            conv0_int16(px[i + 1], z0);
            gdn_quant(z0, 32, 0, h1[(i + 1) & 1]);
        }
        /* c. aider a finir conv2 de l'image i */
        for (nth = 0; nth < nb_travailleurs && nth < NB_TRAVAILLEURS; nth++)
            if (pthread_create(&th[nth], NULL, aide_cpu_flux, j) != 0) break;
        if (nth == 0) aide_cpu_flux(j);
        for (k = 0; k < nth; k++) pthread_join(th[k], NULL);
        pthread_mutex_lock(&flux_m);
        while (j->faites < j->L.ntaches) pthread_cond_wait(&flux_c, &flux_m);   /* taches FPGA en cours */
        j->publiee = 0;
        pthread_mutex_unlock(&flux_m);
        if (i + 1 < n) publier_job(i + 1, h1[(i + 1) & 1], z2[(i + 1) & 1]);
        /* d. fin de l'image i (CPU), pendant que le FPGA commence l'image i+1 */
        gdn_quant(z2[i & 1], 16, 1, h3);
        conv_int8(h3, 16, W4H, CIN, CIN, SC4, B4, z4, MODE_CPU, 0, &cpu_dummy, &fpga_dummy);
        gdn_quant(z4, 8, 2, h5);
        conv_int8(h5, 8, W6H, NB_LATENTS, C6PAD, SC6, B6, y + (size_t)i * NB_LATENTS * 16, MODE_CPU, 0,
                  &cpu_dummy, &fpga_dummy);
    }
    pthread_mutex_lock(&flux_m);
    flux_fin = 1;
    pthread_cond_broadcast(&flux_c);
    pthread_mutex_unlock(&flux_m);
    pthread_join(th_fpga, NULL);
    *tf = flux_taches_fpga; *tc = flux_taches_cpu;                     /* en tuiles de 16 canaux */
    return now_s() - t0;
}
#else
/* ------------------------------------------------------------------------- */
/* Mode flux sans FPGA : les images a la suite, chacune par le codeur int8 B   */
/* (les 2 coeurs travaillent deja sur chaque couche ; rien a recouvrir).        */
/* ------------------------------------------------------------------------- */
static double encoder_flux(const unsigned char *const *px, int n, float *y, int *tf, int *tc) {
    temps_t T;
    int i;
    double t0 = now_s();
    *tf = *tc = 0;
    for (i = 0; i < n; i++) {
        memcpy(PX, px[i], sizeof(PX));
        encoder_int8(NULL, y + (size_t)i * NB_LATENTS * 16, MODE_CPU, &T);
        *tc += T.nb_cpu;
    }
    return now_s() - t0;
}
#endif /* AVEC_FPGA */

/* Codeur flottant (A) : exactement l'export Acetone (memes noyaux, meme ordre des calculs) */
static double t_gdn_exact;                      /* GDN exact du mode A (diagnostic) */
static double encoder_float(const float *img, float *y) {
    static float z[CIN * 32 * 32], g[CIN * 32 * 32];
    double t = now_s(), u;
    conv_f32(img, 3, 64, 64, W0, B0, z, CIN, 32, 32, 5, 2, 2);
    u = now_s(); gdn_f32(z, CIN, 32 * 32, GDN_ROW[0], GDN_COL[0], GDN_VAL[0], GDN_BETA[0], g); t_gdn_exact += now_s() - u;
    conv_f32(g, CIN, 32, 32, W2F, B2, z, CIN, 16, 16, 5, 2, 2);
    u = now_s(); gdn_f32(z, CIN, 16 * 16, GDN_ROW[1], GDN_COL[1], GDN_VAL[1], GDN_BETA[1], g); t_gdn_exact += now_s() - u;
    conv_f32(g, CIN, 16, 16, W4F, B4, z, CIN, 8, 8, 5, 2, 2);
    u = now_s(); gdn_f32(z, CIN, 8 * 8, GDN_ROW[2], GDN_COL[2], GDN_VAL[2], GDN_BETA[2], g); t_gdn_exact += now_s() - u;
    conv_f32(g, CIN, 8, 8, W6F, B6, y, NB_LATENTS, 4, 4, 5, 2, 2);
    return now_s() - t;
}

#define N_Y (NB_LATENTS * 16)

static int compter_ecarts(const float *a, const float *b, float *emax) {
    int i, d = 0; float e = 0;
    for (i = 0; i < N_Y; i++) {
        float x = fabsf(a[i] - b[i]);
        if (x > e) e = x;
        if (rintf(a[i] - MEDIANES[i / 16]) != rintf(b[i] - MEDIANES[i / 16])) d++;   /* symboles */
    }
    *emax = e;
    return d;
}

static void afficher(const char *nom, const temps_t *T, double total) {
    printf("%-34s : %7.1f ms  (conv0+GDN %6.1f ms | conv2/4/6 %6.1f ms, tuiles CPU %3d / FPGA %3d)\n",
           nom, 1e3 * total, 1e3 * T->conv0_gdn, 1e3 * T->convs, T->nb_cpu, T->nb_fpga);
}

/* Poids de conv2 dans les 2 accelerateurs (64 canaux chacun), charges une seule fois.
   C'est le seul endroit ou les accelerateurs sont declares a LoCod. */
static double t_charge_poids;
#if AVEC_FPGA
static int charger_poids_fpga(void) {
    int i;
    double t;
    memset(P, 0, sizeof(P));
    for (i = 0; i < NB_ACC; i++) {
        P[i].charger_poids = 1;
        memcpy(P[i].w, W2H + (size_t)i * CA * 25 * CIN, sizeof(P[i].w));
    }
#ifndef SANS_LOCOD
/*@@APPELS_FPGA@@*/
    for (i = 0; i < NB_ACC; i++) wait_accelerator(&R[i], i);
    t_charge_poids = now_s() - t;
#else
    t = now_s();
    for (i = 0; i < NB_ACC; i++) ACCEL[i](&P[i], &R[i]);
    t_charge_poids = now_s() - t;
#endif
    return 0;
}
#else
static int charger_poids_fpga(void) { t_charge_poids = 0; return 0; }   /* pas de FPGA */
#endif /* AVEC_FPGA */

/* ./locod-cpu --flux image1.png image2.png ... : toutes les images a la chaine (mode E avec FPGA,
   mode B sans FPGA), latents ecrits a la suite dans latents_flux.bin (NB_LATENTS x 4x4 float32
   par image, dans l'ordre des fichiers). */
static int main_flux(int n, char **noms) {
    static float img[3 * 64 * 64];
    unsigned char **pxs = (unsigned char **)malloc(sizeof(unsigned char *) * n);
    float *y = (float *)malloc(sizeof(float) * (size_t)n * NB_LATENTS * 16);
    int i, k, tf, tc;
    double t;
    FILE *f;
    if (!pxs || !y) { printf("memoire insuffisante\n"); return 1; }
    for (i = 0; i < n; i++) {
        pxs[i] = (unsigned char *)malloc(3 * 64 * 64);
        if (!pxs[i] || lire_image(noms[i], img) != 0) return 1;
        for (k = 0; k < 3 * 64 * 64; k++) {
            float v = rintf(img[k] * 255.0f);
            pxs[i][k] = (unsigned char)(v < 0 ? 0 : v > 255 ? 255 : v);
        }
    }
    if (charger_poids_fpga() != 0) return 1;
    t = encoder_flux((const unsigned char *const *)pxs, n, y, &tf, &tc);
#if AVEC_FPGA
    printf("flux de %d images : %.1f ms au total, %.1f ms par image (tuiles conv2 CPU %d / FPGA %d, PART_CPU %s)\n",
           n, 1e3 * t, 1e3 * t / n, tc, tf, getenv("PART_CPU") ? getenv("PART_CPU") : "dynamique");
#else
    printf("flux de %d images (qualite %d, int8, CPU seul) : %.1f ms au total, %.1f ms par image\n",
           n, QUALITE, 1e3 * t, 1e3 * t / n);
    (void)tf; (void)tc;
#endif
#ifndef SANS_LOCOD
    deinit_locod();
#endif
    f = fopen("latents_flux.bin", "wb");
    if (!f || fwrite(y, sizeof(float), (size_t)n * NB_LATENTS * 16, f) != (size_t)n * NB_LATENTS * 16) {
        printf("ecriture de latents_flux.bin impossible\n"); return 1;
    }
    fclose(f);
    printf("latents (%d x %dx4x4 float32) ecrits dans latents_flux.bin\n", n, NB_LATENTS);
    return 0;
}

#define N_FLUX 16
int main(int argc, char **argv) {
    static float img[3 * 64 * 64], y_float[N_Y], y_cpu[N_Y], y_tmp[N_Y];
#if AVEC_FPGA
    static float y_fpga[N_Y], y_mixte[N_Y];
    double prep, att, tuile_fpga_moy, fpga_un = 0, fpga_deux = 0, t_charge = 0;
    temps_t T, TC;
#endif
    const float *y_final;                        /* latents ecrits : D avec FPGA, B sans FPGA */
    const char *sortie = argc > 2 ? argv[2] : "latents.bin";
    int image_test = argc < 2, ok = 1, d, i;
    float e;
    double t, tA1, tB1, tuile_cpu_moy, tA_gdn = 0, gq_copie, gq_csr, gq_fin;
    temps_t TB, TB1;
    FILE *f;

    W2H = vers_hwc(W2Q, CIN); W4H = vers_hwc(W4Q, CIN); W6H = vers_hwc(W6Q, C6PAD);
    choisir_gdn_quant();
    if (argc > 2 && strcmp(argv[1], "--flux") == 0) return main_flux(argc - 2, argv + 2);
    printf("Codeur bmshj2018-factorized qualite %d : %d canaux, %d latents actifs, %s\n",
           QUALITE, CIN, NB_LATENTS, AVEC_FPGA ? "CPU + FPGA" : "CPU seul (sans FPGA)");
    if (image_test) {
        for (i = 0; i < 3 * 64 * 64; i++) img[i] = IMG_TEST[i] / 255.0f;
        printf("Image de test integree (%s)\n", NOM_IMG_TEST);
    } else if (lire_image(argv[1], img) != 0) return 1;
    for (i = 0; i < 3 * 64 * 64; i++) {              /* pixels entiers pour conv0 entier */
        float v = rintf(img[i] * 255.0f);
        PX[i] = (unsigned char)(v < 0 ? 0 : v > 255 ? 255 : v);
    }

    /* A. tout flottant sur le CPU (reference : export Aidge / Acetone) */
    t_gdn_exact = 0;
    t = encoder_float(img, y_float);
    tA_gdn = t_gdn_exact;
    printf("%-34s : %7.1f ms\n", "A. flottant, tout CPU (= Aidge)", 1e3 * t);

    /* B. int8, convolutions sur le CPU seul */
    memset(t_gq_copie, 0, sizeof(t_gq_copie)); memset(t_gq_csr, 0, sizeof(t_gq_csr)); memset(t_gq_fin, 0, sizeof(t_gq_fin));
    t = now_s(); encoder_int8(img, y_cpu, MODE_CPU, &TB); t = now_s() - t;
    gq_copie = t_gq_copie[0]; gq_csr = t_gq_csr[0]; gq_fin = t_gq_fin[0];
    afficher("B. int8, convolutions CPU seul", &TB, t);
    tuile_cpu_moy = nb_mes_cpu ? somme_cpu / nb_mes_cpu : 0;

#if AVEC_FPGA
    if (charger_poids_fpga() != 0) return 1;
    t_charge = t_charge_poids;
    /* C. int8, conv2 sur le FPGA seul */
    t_prep_fpga = t_attente_fpga = 0; somme_fpga = 0; nb_mes_fpga = 0;
    t = now_s(); encoder_int8(img, y_fpga, MODE_FPGA, &TC); t = now_s() - t;
    prep = t_prep_fpga; att = t_attente_fpga;
    tuile_fpga_moy = nb_mes_fpga ? somme_fpga / nb_mes_fpga : 0;
    afficher("C. int8, conv2 FPGA (+ CPU hors FPGA)", &TC, t);
    /* D. int8, convolutions FPGA + CPU */
    t = now_s(); encoder_int8(img, y_mixte, MODE_MIXTE, &T); t = now_s() - t;
    afficher("D. int8, conv2 sur FPGA + CPU", &T, t);
    y_final = y_mixte;
#else
    y_final = y_cpu;
#endif

    /* E. flux de N_FLUX images (ici la meme image) : avec FPGA, le FPGA travaille en continu ;
       sans FPGA, B enchaine les images (regime permanent, caches chauds) */
    {
        static float y_flux[N_FLUX * N_Y];
        const unsigned char *pxs[N_FLUX];
        int tf, tc, same = 1;
        for (i = 0; i < N_FLUX; i++) pxs[i] = PX;
        t = encoder_flux(pxs, N_FLUX, y_flux, &tf, &tc);
        for (i = 0; i < N_FLUX; i++) if (memcmp(y_flux + (size_t)i * N_Y, y_final, N_Y * sizeof(float)) != 0) same = 0;
#if AVEC_FPGA
        printf("%-34s : %7.1f ms par image (%d images a la chaine, tuiles conv2 CPU %d / FPGA %d, PART_CPU %s)\n",
               "E. int8, flux, FPGA en continu", 1e3 * t / N_FLUX, N_FLUX, tc, tf,
               getenv("PART_CPU") ? getenv("PART_CPU") : "dynamique");
        printf("E : resultats identiques a D pour les %d images : %s\n", N_FLUX, same ? "OUI" : "NON");
#else
        printf("%-34s : %7.1f ms par image (%d images a la chaine)\n",
               "E. int8, flux, CPU seul", 1e3 * t / N_FLUX, N_FLUX);
        printf("E : resultats identiques a B pour les %d images : %s\n", N_FLUX, same ? "OUI" : "NON");
        (void)tf; (void)tc;
#endif
        ok = ok && same;
    }
    /* Diagnostic : coeurs, passage a l'echelle sur 2 fils, detail du FPGA */
#if AVEC_FPGA
    banc_fpga(&fpga_un, &fpga_deux);
#endif
    noyaux_nb_fils = 1; nb_travailleurs = 1;
    tA1 = encoder_float(img, y_tmp);
    tB1 = now_s(); encoder_int8(img, y_tmp, MODE_CPU, &TB1); tB1 = now_s() - tB1;
    noyaux_nb_fils = NB_THREADS; nb_travailleurs = NB_TRAVAILLEURS;
#ifndef SANS_LOCOD
    deinit_locod();
#endif
    printf("--- Diagnostic\n");
    printf("coeurs en ligne : %ld | fils : noyaux %d, tuiles CPU %d\n",
           sysconf(_SC_NPROCESSORS_ONLN), NB_THREADS, NB_TRAVAILLEURS);
    printf("A sur 1 fil : %.1f ms | B sur 1 fil : %.1f ms (conv0+GDN %.1f, conv2/4/6 %.1f)\n",
           1e3 * tA1, 1e3 * tB1, 1e3 * TB1.conv0_gdn, 1e3 * TB1.convs);
#if AVEC_FPGA
    printf("conv2/conv4/conv6 : B %.1f/%.1f/%.1f ms | C %.1f/%.1f/%.1f ms | D %.1f/%.1f/%.1f ms\n",
           1e3 * TB.couche[0], 1e3 * TB.couche[1], 1e3 * TB.couche[2],
           1e3 * TC.couche[0], 1e3 * TC.couche[1], 1e3 * TC.couche[2],
           1e3 * T.couche[0], 1e3 * T.couche[1], 1e3 * T.couche[2]);
    printf("C : preparation et copie des tuiles par le CPU %.1f ms, attente du FPGA %.1f ms\n",
           1e3 * prep, 1e3 * att);
#else
    printf("conv2/conv4/conv6 : B %.1f/%.1f/%.1f ms\n",
           1e3 * TB.couche[0], 1e3 * TB.couche[1], 1e3 * TB.couche[2]);
#endif
    printf("B : conv0 %.1f ms, GDN + quantification %.1f ms (GDN exact du mode A : %.1f ms)\n",
           1e3 * TB.conv0, 1e3 * TB.gdn, 1e3 * tA_gdn);
    printf("GDN rapide (B, fil 0, 3 couches) : copie + carres %.1f ms | sommes creuses + 1/sqrt + quantification %.1f ms | rangement HWC %.1f ms\n",
           1e3 * gq_copie, 1e3 * gq_csr, 1e3 * gq_fin);
    printf("GDN + quantification, couche 1 : version rapide (1/sqrt NEON) %.2f ms | version exacte %.2f ms -> %s retenue\n",
           1e3 * t_gdnq_rapide, 1e3 * t_gdnq_exact, gdn_quant == gdn_quant_rapide ? "rapide" : "exacte");
#if AVEC_FPGA
    printf("duree d'une tache de %d canaux : CPU %.2f ms par fil (B) | FPGA %.2f ms par accelerateur, %d en parallele (C)\n",
           CA, 1e3 * tuile_cpu_moy, 1e3 * tuile_fpga_moy, NB_ACC);
    printf("chargement des poids de conv2 dans le FPGA (une fois) : %.1f ms\n", 1e3 * t_charge);
    printf("banc FPGA (conv2, tache de %d canaux) : 1 accelerateur seul %.2f ms | %d accelerateur(s) ensemble %.2f ms\n",
           CA, 1e3 * fpga_un, NB_ACC, 1e3 * fpga_deux);
#else
    printf("duree d'une tache de 64 canaux (CIN = %d) : CPU %.2f ms par fil (B)\n", CIN, 1e3 * tuile_cpu_moy);
#endif
    printf("---\n");

    /* Verifications */
#if AVEC_FPGA
    {
        int same = memcmp(y_cpu, y_fpga, sizeof(y_cpu)) == 0 && memcmp(y_cpu, y_mixte, sizeof(y_cpu)) == 0;
        printf("int8 : B, C et D identiques bit a bit : %s\n", same ? "OUI" : "NON");
        ok = ok && same;
    }
#endif
    d = compter_ecarts(y_float, y_final, &e);
    printf("int8 / flottant : ecart max %.3f, symboles differents %d / %d\n", e, d, N_Y);
    if (image_test) {
        d = compter_ecarts(y_float, Y_FLOAT_REF, &e);
        printf("A / Python flottant : ecart max %.2e, symboles differents %d\n", e, d);
        ok = ok && d <= 2;    /* tolerance : arrondi flottant C / PyTorch a la frontiere d'un symbole */
        d = compter_ecarts(y_final, Y_INT8_REF, &e);
        printf("%s / Python int8     : ecart max %.2e, symboles differents %d\n", AVEC_FPGA ? "D" : "B", e, d);
        ok = ok && d <= 2;     /* tolerance : arrondis flottants du GDN (Python / C) avant quantification */
    }

    f = fopen(sortie, "wb");
    if (!f || fwrite(y_final, sizeof(float), N_Y, f) != N_Y) { printf("ecriture de %s impossible\n", sortie); return 1; }
    fclose(f);
    printf("latents int8 (%s) %dx4x4 ecrits dans %s (canaux actifs : voir canaux_latents.json)\n",
           AVEC_FPGA ? "D" : "B", NB_LATENTS, sortie);
    printf("Verification : %s\n", ok ? "OK" : "ERREUR");
    return ok ? 0 : 1;
}
#endif //LOCOD_FPGA
