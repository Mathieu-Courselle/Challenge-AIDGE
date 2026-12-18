/*
 * Noyaux de calcul du codeur g_a (bmshj2018-factorized) pour l'export Aidge / Acetone.
 * Cible : ARM Cortex-A9 (PYNQ-Z2, 2 coeurs, NEON) ; version C portable ailleurs (PC).
 *
 *  - conv_f32 : convolution KxK, pas S, remplissage P par des zeros (PaddedConv2D d'Aidge).
 *  - gdn_f32  : GDN fusionne y = x / sqrt(beta + gamma * x^2), gamma creux (format CSR).
 *
 * Choix :
 *  - NEON par intrinsics (arm_neon.h), SSE2 sur PC : vectorise meme en -O2 et sans
 *    -ffast-math (c'est le cas dans locod.sh). VMLA NEON n'est pas fusionne, comme le VFP :
 *  - chaque sortie recoit ses termes dans le MEME ORDRE qu'Aidge (biais, puis canal d'entree,
 *    ligne et colonne du noyau) : resultat identique bit a bit a Aidge (sauf nombres
 *    denormaux, que NEON met a zero ; jamais rencontre ici) ;
 *  - l'entree est recopiee une fois, bordee de zeros : plus aucun test de bord dans les boucles ;
 *  - chaque fil termine un bloc de 4 canaux de sortie sur TOUS les canaux d'entree avant de
 *    passer au suivant : le bloc (4 x OH x OW float, 16 ko au plus) reste dans le cache L1.
 *    (Parcourir d'abord les canaux d'entree obligeait a relire toutes les sorties 5 x CI fois :
 *    sur Cortex-A9, ces sorties ne tenaient pas dans les caches et repartaient en DDR.) ;
 *  - 4 canaux de sortie x 8 pixels a la fois (8 accumulateurs : couvre la latence de VMLA),
 *    les 5 colonnes du noyau accumulees en registres ;
 *  - NB_THREADS fils d'execution (pthreads, defaut 2 = les 2 coeurs du Zynq) se partagent les
 *    canaux de sortie (convolution) ou les pixels (GDN). NB_THREADS=1 : pas de pthread.
 *    noyaux_nb_fils permet d'en utiliser moins a l'execution (mesures).
 *  - sqrt et division restent exactes (VFP), pour garder le bit a bit.
 */
#ifndef NOYAUX_GA_H
#define NOYAUX_GA_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef NB_THREADS
#define NB_THREADS 2
#endif
#if NB_THREADS > 1
#include <pthread.h>
#endif
/* Vecteurs de 4 float : NEON (ARM) ou SSE2 (PC x86-64). Multiplication puis addition, chacune
   arrondie (non fusionnees) : exactement comme le calcul scalaire, donc bit a bit identique. */
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define NOYAUX_SIMD 1
typedef float32x4_t v4f;
#define V_LD(p)        vld1q_f32(p)
#define V_ST(p, v)     vst1q_f32((p), (v))
#define V_DUP(s)       vdupq_n_f32(s)
#define V_MLA(a, v, s) vmlaq_n_f32((a), (v), (s))
#define V_LD2(p)       vld2q_f32(p).val[0]            /* p[0], p[2], p[4], p[6] */
#define V_LDDUP(p)     vld1q_dup_f32(p)               /* charge un scalaire directement en NEON */
#define V_MLAV(a, v, w) vmlaq_f32((a), (v), (w))
#elif defined(__SSE2__)
#include <emmintrin.h>
#define NOYAUX_SIMD 1
typedef __m128 v4f;
#define V_LD(p)        _mm_loadu_ps(p)
#define V_ST(p, v)     _mm_storeu_ps((p), (v))
#define V_DUP(s)       _mm_set1_ps(s)
#define V_MLA(a, v, s) _mm_add_ps((a), _mm_mul_ps((v), _mm_set1_ps(s)))
#define V_LD2(p)       _mm_shuffle_ps(_mm_loadu_ps(p), _mm_loadu_ps((p) + 4), _MM_SHUFFLE(2, 0, 2, 0))
#define V_LDDUP(p)     _mm_load1_ps(p)
#define V_MLAV(a, v, w) _mm_add_ps((a), _mm_mul_ps((v), (w)))
#endif

/* ------------------------------------------------------------------------- */
/* Execution parallele : fn(arg_t) pour t = 0..NB_THREADS-1                   */
/* ------------------------------------------------------------------------- */
typedef void (*noyau_tache_t)(void *);
static int noyaux_nb_fils = NB_THREADS;   /* nombre de fils utilises (1..NB_THREADS) */

static void noyau_parallele(noyau_tache_t fn, void *args, size_t taille_arg, int n)
{
#if NB_THREADS > 1
    pthread_t th[NB_THREADS];
    int ok[NB_THREADS];
    int t;
    for (t = 1; t < n; ++t)
        ok[t] = pthread_create(&th[t], NULL, (void *(*)(void *))fn, (char *)args + t * taille_arg) == 0;
    fn(args);
    for (t = 1; t < n; ++t) {
        if (ok[t]) pthread_join(th[t], NULL);
        else fn((char *)args + t * taille_arg);       /* creation impossible : calcul ici */
    }
#else
    int t;
    for (t = 0; t < n; ++t) fn((char *)args + t * taille_arg);
#endif
}

/* ------------------------------------------------------------------------- */
/* Convolution KxK, pas S, remplissage P (zeros), NCHW, lot de 1             */
/* ------------------------------------------------------------------------- */
typedef struct {
    const float *x; int CI, H, W;            /* x : entree DEJA bordee, [CI][H+2P][W+2P] */
    const float *w; const float *b;
    float *y; int C, OH, OW;
    int K, S, P;
    int c0, c1;                 /* canaux de sortie traites par ce fil */
} conv_args_t;

/* Ajoute la contribution du canal d'entree (deja borde, largeur WP) a nb canaux de sortie. */
static void conv_canal(const conv_args_t *a, const float *xp, int WP, int i, int c, int nb)
{
    const int K = a->K, S = a->S, OH = a->OH, OW = a->OW, KK = K * K;
    const float *wj[4];
    int j, m, h, q, n;
    for (j = 0; j < 4; ++j) wj[j] = a->w + ((size_t)(c + (j < nb ? j : 0)) * a->CI + i) * KK;

    /* sorties traitees par paquets de 8 puis de 4 (8 = 2 x 4 : 8 accumulateurs independants
       pour 4 canaux, ce qui couvre la latence de VMLA sur Cortex-A9) */
    int n8 = 0, n4 = 0;
#ifdef NOYAUX_SIMD
    if (S == 1 || S == 2) {
        int lu = (S == 2) ? 8 : 4;                    /* valeurs lues par paquet de 4 sorties */
        while (n4 + 4 <= OW && S * n4 + (K - 1) + lu <= WP) n4 += 4;
        n8 = n4 - n4 % 8;
    }
#endif
    (void)n8; (void)n4;
    for (m = 0; m < OH; ++m) {
        float *yr[4];
        for (j = 0; j < 4; ++j) yr[j] = a->y + ((size_t)(c + (j < nb ? j : 0)) * OH + m) * OW;
        for (h = 0; h < K; ++h) {
            const float *xr = xp + (size_t)(m * S + h) * WP;
            n = 0;
#ifdef NOYAUX_SIMD
#define V_X(nn) ((S == 2) ? V_LD2(xr + 2 * (nn) + q) : V_LD(xr + (nn) + q))
            if (nb == 4) {
                for (; n < n8; n += 8) {
                    v4f a0 = V_LD(yr[0] + n), a1 = V_LD(yr[1] + n), a2 = V_LD(yr[2] + n), a3 = V_LD(yr[3] + n);
                    v4f b0 = V_LD(yr[0] + n + 4), b1 = V_LD(yr[1] + n + 4), b2 = V_LD(yr[2] + n + 4), b3 = V_LD(yr[3] + n + 4);
                    for (q = 0; q < K; ++q) {
                        const v4f w0 = V_LDDUP(&wj[0][h * K + q]), w1 = V_LDDUP(&wj[1][h * K + q]);
                        const v4f w2 = V_LDDUP(&wj[2][h * K + q]), w3 = V_LDDUP(&wj[3][h * K + q]);
                        v4f u = V_X(n), v = V_X(n + 4);
                        a0 = V_MLAV(a0, u, w0); a1 = V_MLAV(a1, u, w1); a2 = V_MLAV(a2, u, w2); a3 = V_MLAV(a3, u, w3);
                        b0 = V_MLAV(b0, v, w0); b1 = V_MLAV(b1, v, w1); b2 = V_MLAV(b2, v, w2); b3 = V_MLAV(b3, v, w3);
                    }
                    V_ST(yr[0] + n, a0); V_ST(yr[1] + n, a1); V_ST(yr[2] + n, a2); V_ST(yr[3] + n, a3);
                    V_ST(yr[0] + n + 4, b0); V_ST(yr[1] + n + 4, b1); V_ST(yr[2] + n + 4, b2); V_ST(yr[3] + n + 4, b3);
                }
                for (; n < n4; n += 4) {
                    v4f a0 = V_LD(yr[0] + n), a1 = V_LD(yr[1] + n), a2 = V_LD(yr[2] + n), a3 = V_LD(yr[3] + n);
                    for (q = 0; q < K; ++q) {
                        v4f u = V_X(n);
                        a0 = V_MLAV(a0, u, V_LDDUP(&wj[0][h * K + q])); a1 = V_MLAV(a1, u, V_LDDUP(&wj[1][h * K + q]));
                        a2 = V_MLAV(a2, u, V_LDDUP(&wj[2][h * K + q])); a3 = V_MLAV(a3, u, V_LDDUP(&wj[3][h * K + q]));
                    }
                    V_ST(yr[0] + n, a0); V_ST(yr[1] + n, a1); V_ST(yr[2] + n, a2); V_ST(yr[3] + n, a3);
                }
            } else {
                for (; n < n4; n += 4)
                    for (j = 0; j < nb; ++j) {
                        v4f aj = V_LD(yr[j] + n);
                        for (q = 0; q < K; ++q) aj = V_MLA(aj, V_X(n), wj[j][h * K + q]);
                        V_ST(yr[j] + n, aj);
                    }
            }
#undef V_X
#endif
            /* reste (ou tout, sans SIMD) : meme ordre des termes */
            for (j = 0; j < nb; ++j) {
                const float *wr = wj[j] + h * K;
                float *y = yr[j];
                int nn;
                for (nn = n; nn < OW; ++nn) {
                    float s = y[nn];
                    const float *xs = xr + nn * S;
                    for (q = 0; q < K; ++q) s += wr[q] * xs[q];
                    y[nn] = s;
                }
            }
        }
    }
}

static void conv_tache(void *arg)
{
    const conv_args_t *a = (const conv_args_t *)arg;
    const int HP = a->H + 2 * a->P, WP = a->W + 2 * a->P;
    int c, i, r, nb;
    for (c = a->c0; c < a->c1; c += 4) {
        nb = (a->c1 - c) < 4 ? (a->c1 - c) : 4;
        for (i = 0; i < nb; ++i) {                          /* sortie = biais */
            float *y = a->y + (size_t)(c + i) * a->OH * a->OW, b = a->b ? a->b[c + i] : 0.0f;
            for (r = 0; r < a->OH * a->OW; ++r) y[r] = b;
        }
        for (i = 0; i < a->CI; ++i)                         /* bloc termine sur tous les canaux */
            conv_canal(a, a->x + (size_t)i * HP * WP, WP, i, c, nb);
    }
}

static void conv_f32(const float *x, int CI, int H, int W, const float *w, const float *b,
                     float *y, int C, int OH, int OW, int K, int S, int P)
{
    conv_args_t a[NB_THREADS];
    const int HP = H + 2 * P, WP = W + 2 * P;
    int t, i, r, n = noyaux_nb_fils, blocs = (C + 3) / 4;
    float *xp = (float *)calloc((size_t)CI * HP * WP + 8, sizeof(float));   /* +8 : lectures vld2 */
    if (!xp) abort();
    for (i = 0; i < CI; ++i)                                /* entree bordee de P zeros */
        for (r = 0; r < H; ++r)
            memcpy(xp + ((size_t)i * HP + r + P) * WP + P, x + ((size_t)i * H + r) * W, sizeof(float) * W);
    if (n > NB_THREADS) n = NB_THREADS;
    if (n < 1) n = 1;
    if (n > blocs) n = blocs;
    for (t = 0; t < n; ++t) {
        conv_args_t v = { xp, CI, H, W, w, b, y, C, OH, OW, K, S, P, 0, 0 };
        v.c0 = 4 * (blocs * t / n);
        v.c1 = 4 * (blocs * (t + 1) / n);
        if (v.c1 > C) v.c1 = C;
        a[t] = v;
    }
    noyau_parallele(conv_tache, a, sizeof(conv_args_t), n);
    free(xp);
}

/* ------------------------------------------------------------------------- */
/* GDN : out[c][p] = x[c][p] / sqrt(beta[c] + sum_i gamma[c][i] * x[i][p]^2) */
/* gamma creux : ligne c = val[row[c] .. row[c+1]-1], colonnes col[...]      */
/* ------------------------------------------------------------------------- */
#define GDN_BLOC 32                    /* pixels traites ensemble (8 registres SIMD) */
#define GDN_CMAX 256

typedef struct {
    const float *x; int C, HW;
    const int *row; const unsigned short *col; const float *val; const float *beta;
    float *out;
    int p0, p1;                        /* pixels traites par ce fil */
} gdn_args_t;

static void gdn_tache(void *arg)
{
    const gdn_args_t *a = (const gdn_args_t *)arg;
    static __thread float x2[GDN_CMAX * GDN_BLOC];
    const int C = a->C, HW = a->HW;
    int p, c, i, k, n;
    for (p = a->p0; p < a->p1; p += GDN_BLOC) {
        int np = (a->p1 - p) < GDN_BLOC ? (a->p1 - p) : GDN_BLOC;
        for (i = 0; i < C; ++i)                                 /* x^2 du bloc (Mul d'Aidge) */
            for (n = 0; n < np; ++n) {
                float v = a->x[(size_t)i * HW + p + n];
                x2[i * GDN_BLOC + n] = v * v;
            }
        for (c = 0; c < C; ++c) {
            float s[GDN_BLOC];
            const float bc = a->beta[c];
#ifdef NOYAUX_SIMD
            if (np == GDN_BLOC) {
                v4f s0 = V_DUP(bc), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
                for (k = a->row[c]; k < a->row[c + 1]; ++k) {
                    const float *xi = x2 + a->col[k] * GDN_BLOC;
                    const v4f g = V_LDDUP(&a->val[k]);
                    s0 = V_MLAV(s0, V_LD(xi), g);      s1 = V_MLAV(s1, V_LD(xi + 4), g);
                    s2 = V_MLAV(s2, V_LD(xi + 8), g);  s3 = V_MLAV(s3, V_LD(xi + 12), g);
                    s4 = V_MLAV(s4, V_LD(xi + 16), g); s5 = V_MLAV(s5, V_LD(xi + 20), g);
                    s6 = V_MLAV(s6, V_LD(xi + 24), g); s7 = V_MLAV(s7, V_LD(xi + 28), g);
                }
                V_ST(s, s0); V_ST(s + 4, s1); V_ST(s + 8, s2); V_ST(s + 12, s3);
                V_ST(s + 16, s4); V_ST(s + 20, s5); V_ST(s + 24, s6); V_ST(s + 28, s7);
            } else
#endif
            {
                for (n = 0; n < np; ++n) s[n] = bc;
                for (k = a->row[c]; k < a->row[c + 1]; ++k) {
                    const float *xi = x2 + a->col[k] * GDN_BLOC;
                    const float g = a->val[k];
                    for (n = 0; n < np; ++n) s[n] += xi[n] * g;
                }
            }
            for (n = 0; n < np; ++n) {                          /* Sqrt puis Div d'Aidge */
                size_t o = (size_t)c * HW + p + n;
                a->out[o] = a->x[o] / sqrtf(s[n]);
            }
        }
    }
}

static void gdn_f32(const float *x, int C, int HW, const int *row, const unsigned short *col,
                    const float *val, const float *beta, float *out)
{
    gdn_args_t a[NB_THREADS];
    int t, n = noyaux_nb_fils, blocs = (HW + GDN_BLOC - 1) / GDN_BLOC;
    if (n > NB_THREADS) n = NB_THREADS;
    if (n < 1) n = 1;
    if (C > GDN_CMAX) abort();                      /* tampon x2 trop petit : augmenter GDN_CMAX */
    if (n > blocs) n = blocs;
    for (t = 0; t < n; ++t) {
        gdn_args_t v = { x, C, HW, row, col, val, beta, out, 0, 0 };
        v.p0 = GDN_BLOC * (blocs * t / n);
        v.p1 = GDN_BLOC * (blocs * (t + 1) / n);
        if (v.p1 > HW) v.p1 = HW;
        a[t] = v;
    }
    noyau_parallele(gdn_tache, a, sizeof(gdn_args_t), n);
}

#endif /* NOYAUX_GA_H */
