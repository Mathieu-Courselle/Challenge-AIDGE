/* balle.c : bmshj2018_factorized complet en C (float32, NEON) + codage entropique rANS.
   Compresse puis decompresse des images 64x64 RGB, mesure taille, PSNR et temps.
   Usage : ./balle weights.bin images.bin N sortie.csv [check.bin|-] [recon.bin]

   Branchement du code Acetone (voir README) :
     -DUSE_ACETONE_ENC : le reseau encodeur g_a est remplace par ga_forward() (export Acetone de ga.onnx)
     -DUSE_ACETONE_DEC : le reseau decodeur g_s est remplace par gs_forward() (export Acetone de gs.onnx)
   Le reste (arrondi, codeur rANS, mesures) est inchange : les trois metriques restent comparables.
   -DSTUB_ACETONE : auto test du branchement (ga_forward / gs_forward sont alors ecrits avec le code de ce fichier).
   Compilation carte : $CC -O2 -std=gnu11 -pthread balle.c -o balle -lm   (voir README)
   Noyau int8 (poids du QAT) : variable d'environnement BALLE_INT8=int8.bin (voir 08_affinage/affiner_qat.py et export_int8.py) ;
   les convolutions de g_a et g_s se font alors en entiers 8 bits NEON, GDN et codage restent en flottant.
   Fils de calcul : variable d'environnement BALLE_THREADS (defaut 1 = comportement d'origine ; 2 = les deux coeurs de la carte).
   Les couches sont decoupees par lignes de sortie : le resultat est identique bit a bit quel que soit le nombre de fils. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <pthread.h>
#include "metriques.h"
#ifdef __ARM_NEON
#include <arm_neon.h>
#else
#error "NEON requis (ou utiliser le shim x86 de test)"
#endif

#define K 5
#define IMG 64
#define PROB_BITS 16
#define RANS_L (1u << 23)

typedef struct { float *w, *b; int cin, cout; } layer_t;
typedef struct { float *gt, *beta; int c; } gdn_t;

static int N, M, CDFL;
static layer_t ga[4], gs[4];
static gdn_t gda[3], gds[3];
static float *medians;
static int32_t *offs, *cdflen, *cdf;

static void *xmalloc(size_t n) { void *p = malloc(n); if (!p) { fprintf(stderr, "memoire insuffisante\n"); exit(1); } return p; }
static float *readf(FILE *f, size_t n) { float *p = xmalloc(n * 4); if (fread(p, 4, n, f) != n) { fprintf(stderr, "fichier de poids tronque\n"); exit(1); } return p; }
static int32_t *readi(FILE *f, size_t n) { int32_t *p = xmalloc(n * 4); if (fread(p, 4, n, f) != n) { fprintf(stderr, "fichier de poids tronque\n"); exit(1); } return p; }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

/* ---- parallelisme : un fil de plus, travail coupe en deux moities (lignes de sortie ou pixels) ---- */
static int NT = 1;
typedef struct { void (*fn)(void *, int, int); void *a; int lo, hi; } pjob_t;
static void *pj_run(void *p) { pjob_t *j = p; j->fn(j->a, j->lo, j->hi); return NULL; }
static void par_for(int n, void (*fn)(void *, int, int), void *a) {
    if (NT < 2 || n < 2) { fn(a, 0, n); return; }
    pjob_t j = { fn, a, n / 2, n };
    pthread_t t;
    if (pthread_create(&t, NULL, pj_run, &j)) { fn(a, 0, n); return; }
    fn(a, 0, n / 2);
    pthread_join(t, NULL);
}

/* ---- chronometrage par etape (BALLE_PROFILE=1) : conv, GDN, bordures/quantification, codage rANS ---- */
static int PROF = 0, PHASE = 0;      /* PHASE : 0 = compression, 1 = decompression */
enum { P_CONV, P_GDN, P_PAD, P_RANS, P_NB };
static double prof[2][P_NB];
#define PROF_BEGIN double t_prof = PROF ? now_ms() : 0
#define PROF_END(k) do { if (PROF) prof[PHASE][k] += now_ms() - t_prof; } while (0)

static void load_weights(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "impossible d'ouvrir %s\n", path); exit(1); }
    char mg[4]; int32_t h[3];
    if (fread(mg, 1, 4, f) != 4 || memcmp(mg, "BAL1", 4) || fread(h, 4, 3, f) != 3) { fprintf(stderr, "fichier de poids invalide\n"); exit(1); }
    N = h[0]; M = h[1]; CDFL = h[2];
    int cia[4] = {3, N, N, N}, coa[4] = {N, N, N, M};
    int cis[4] = {M, N, N, N}, cos_[4] = {N, N, N, 8};
    for (int i = 0; i < 4; i++) {
        ga[i].cin = cia[i]; ga[i].cout = coa[i];
        ga[i].w = readf(f, (size_t)K * K * cia[i] * coa[i]); ga[i].b = readf(f, coa[i]);
        if (i < 3) { gda[i].c = N; gda[i].gt = readf(f, (size_t)N * N); gda[i].beta = readf(f, N); }
    }
    for (int i = 0; i < 4; i++) {
        gs[i].cin = cis[i]; gs[i].cout = cos_[i];
        gs[i].w = readf(f, (size_t)K * K * cis[i] * cos_[i]); gs[i].b = readf(f, cos_[i]);
        if (i < 3) { gds[i].c = N; gds[i].gt = readf(f, (size_t)N * N); gds[i].beta = readf(f, N); }
    }
    medians = readf(f, M); offs = readi(f, M); cdflen = readi(f, M); cdf = readi(f, (size_t)M * CDFL);
    fclose(f);
}

/* ---- convolution 5x5 stride 2 padding 2 (entree NHWC deja entouree de 2 pixels de zeros) ---- */
static void conv_s2_rows(const float *inp, const layer_t *L, int hin, int win, float *out, int y0, int y1) {
    const int cin = L->cin, cout = L->cout, wp = win + 4, ow = win / 2;
    (void)hin;
    for (int cb = 0; cb < cout; cb += 8) {
        const float32x4_t bz0 = vld1q_f32(L->b + cb), bz1 = vld1q_f32(L->b + cb + 4);
        for (int y = y0; y < y1; y++)
        for (int x0 = 0; x0 < ow; x0 += 4) {
            float32x4_t a00 = bz0, a01 = bz1, a10 = bz0, a11 = bz1, a20 = bz0, a21 = bz1, a30 = bz0, a31 = bz1;
            for (int ky = 0; ky < K; ky++) for (int kx = 0; kx < K; kx++) {
                const float *w = L->w + (size_t)(ky * K + kx) * cin * cout + cb;
                const float *i0 = inp + (size_t)((2 * y + ky) * wp + 2 * x0 + kx) * cin;
                const float *i1 = i0 + 2 * cin, *i2 = i1 + 2 * cin, *i3 = i2 + 2 * cin;
                for (int ci = 0; ci < cin; ci++) {
                    float32x4_t w0 = vld1q_f32(w), w1 = vld1q_f32(w + 4);
                    w += cout;
                    float s = i0[ci]; a00 = vmlaq_n_f32(a00, w0, s); a01 = vmlaq_n_f32(a01, w1, s);
                    s = i1[ci];       a10 = vmlaq_n_f32(a10, w0, s); a11 = vmlaq_n_f32(a11, w1, s);
                    s = i2[ci];       a20 = vmlaq_n_f32(a20, w0, s); a21 = vmlaq_n_f32(a21, w1, s);
                    s = i3[ci];       a30 = vmlaq_n_f32(a30, w0, s); a31 = vmlaq_n_f32(a31, w1, s);
                }
            }
            float *o = out + (size_t)(y * ow + x0) * cout + cb;
            vst1q_f32(o, a00); vst1q_f32(o + 4, a01); o += cout;
            vst1q_f32(o, a10); vst1q_f32(o + 4, a11); o += cout;
            vst1q_f32(o, a20); vst1q_f32(o + 4, a21); o += cout;
            vst1q_f32(o, a30); vst1q_f32(o + 4, a31);
        }
    }
}

typedef struct { const float *inp; const layer_t *L; int hin, win; float *out; } cjob_t;
static void conv_s2_w(void *a, int lo, int hi) { cjob_t *j = a; conv_s2_rows(j->inp, j->L, j->hin, j->win, j->out, lo, hi); }
static void conv_s2(const float *inp, const layer_t *L, int hin, int win, float *out) {
    PROF_BEGIN;
    cjob_t j = { inp, L, hin, win, out };
    par_for(hin / 2, conv_s2_w, &j);
    PROF_END(P_CONV);
}

/* ---- deconvolution 5x5 stride 2 padding 2 output_padding 1 : sortie 2h x 2w ---- */
/* forme "gather" : un pixel de sortie (oy,ox) recoit les taps ky = oy mod 2 (pas 2), kx = ox mod 2 (pas 2).
   entree NHWC entouree de 1 pixel de zeros. 4 pixels de sortie de meme parite en x par bloc. */
static void deconv_s2_rows(const float *inp, const layer_t *L, int hin, int win, float *out, int y0, int y1) {
    const int cin = L->cin, cout = L->cout, wp = win + 2, ow = 2 * win;
    (void)hin;
    for (int cb = 0; cb < cout; cb += 8) {
        const float32x4_t bz0 = vld1q_f32(L->b + cb), bz1 = vld1q_f32(L->b + cb + 4);
        for (int oy = y0; oy < y1; oy++)
        for (int px = 0; px < 2; px++)
        for (int x0 = 0; x0 < win; x0 += 4) {
            float32x4_t a00 = bz0, a01 = bz1, a10 = bz0, a11 = bz1, a20 = bz0, a21 = bz1, a30 = bz0, a31 = bz1;
            for (int ky = oy & 1; ky < K; ky += 2) {
                const int iy = (oy + 2 - ky) / 2;
                for (int kx = px; kx < K; kx += 2) {
                    const int sx = (px + 2 - kx) / 2;
                    const float *w = L->w + (size_t)(ky * K + kx) * cin * cout + cb;
                    const float *i0 = inp + (size_t)((iy + 1) * wp + (x0 + sx + 1)) * cin;
                    const float *i1 = i0 + cin, *i2 = i1 + cin, *i3 = i2 + cin;
                    for (int ci = 0; ci < cin; ci++) {
                        float32x4_t w0 = vld1q_f32(w), w1 = vld1q_f32(w + 4);
                        w += cout;
                        float s = i0[ci]; a00 = vmlaq_n_f32(a00, w0, s); a01 = vmlaq_n_f32(a01, w1, s);
                        s = i1[ci];       a10 = vmlaq_n_f32(a10, w0, s); a11 = vmlaq_n_f32(a11, w1, s);
                        s = i2[ci];       a20 = vmlaq_n_f32(a20, w0, s); a21 = vmlaq_n_f32(a21, w1, s);
                        s = i3[ci];       a30 = vmlaq_n_f32(a30, w0, s); a31 = vmlaq_n_f32(a31, w1, s);
                    }
                }
            }
            float *o = out + (size_t)(oy * ow + px + 2 * x0) * cout + cb;
            const size_t d = (size_t)2 * cout;   /* pixels de sortie voisins du bloc : un pixel sur deux */
            vst1q_f32(o, a00); vst1q_f32(o + 4, a01); o += d;
            vst1q_f32(o, a10); vst1q_f32(o + 4, a11); o += d;
            vst1q_f32(o, a20); vst1q_f32(o + 4, a21); o += d;
            vst1q_f32(o, a30); vst1q_f32(o + 4, a31);
        }
    }
}

static void deconv_s2_w(void *a, int lo, int hi) { cjob_t *j = a; deconv_s2_rows(j->inp, j->L, j->hin, j->win, j->out, lo, hi); }
static void deconv_s2(const float *inp, const layer_t *L, int hin, int win, float *out) {
    PROF_BEGIN;
    cjob_t j = { inp, L, hin, win, out };
    par_for(2 * hin, deconv_s2_w, &j);
    PROF_END(P_CONV);
}

/* ---- GDN (inverse=0) / IGDN (inverse=1), sur place, NHWC, C = N canaux ----
   sortie_i = x_i / sqrt(t_i)   (GDN)   ou   x_i * sqrt(t_i)   (IGDN),   t_i = beta_i + somme_j gamma_ji * x_j^2
   Version rapide (defaut) : 1/sqrt(t) par estimation NEON + 2 iterations de Newton (precision flottante), pas de division ;
   BALLE_GDN=exact : racine carree et division scalaires (comportement d'origine).
   La matrice gamma (64 Ko) est relue une fois pour 4 pixels au lieu d'une fois par pixel ; l'ordre des sommes est inchange. */
static int GDN_FAST = 1;
static inline float32x4_t gdn_finish(float32x4_t xv, float32x4_t tv, int inverse) {
    if (GDN_FAST) {
        float32x4_t r = vrsqrteq_f32(tv);
        r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(tv, r), r));
        r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(tv, r), r));
        return inverse ? vmulq_f32(vmulq_f32(xv, tv), r) : vmulq_f32(xv, r);
    }
    float t[4], x[4], o[4];
    vst1q_f32(t, tv); vst1q_f32(x, xv);
    for (int k = 0; k < 4; k++) { float n = sqrtf(t[k]); o[k] = inverse ? x[k] * n : x[k] / n; }
    return vld1q_f32(o);
}

/* un pas de 4 entrees pour un pixel : le carre des 4 entrees est lu d'un coup (xq) et sert de multiplicateur par element */
#define GMA4(A0, A1, xq_, w_) do { \
    const float32x2_t xl_ = vget_low_f32(xq_), xh_ = vget_high_f32(xq_); \
    A0 = vmlaq_lane_f32(A0, w0_0, xl_, 0); A1 = vmlaq_lane_f32(A1, w1_0, xl_, 0); \
    A0 = vmlaq_lane_f32(A0, w0_1, xl_, 1); A1 = vmlaq_lane_f32(A1, w1_1, xl_, 1); \
    A0 = vmlaq_lane_f32(A0, w0_2, xh_, 0); A1 = vmlaq_lane_f32(A1, w1_2, xh_, 0); \
    A0 = vmlaq_lane_f32(A0, w0_3, xh_, 1); A1 = vmlaq_lane_f32(A1, w1_3, xh_, 1); } while (0)

/* Traite nb pixels (multiple de 4, au plus 16) : la tranche de gamma (8 colonnes) lue pour le premier groupe de 4 pixels
   reste dans le cache de premier niveau pour les groupes suivants, ce qui divise par nb/4 les lectures de gamma en memoire. */
static void gdn_batch(float *x, const gdn_t *g, int inverse, int p, int nb, float (*x2)[256]) {
    const int C = g->c;
    for (int k = 0; k < nb; k++) { const float *px = x + (size_t)(p + k) * C; for (int i = 0; i < C; i++) x2[k][i] = px[i] * px[i]; }
    for (int cb = 0; cb < C; cb += 8) {
        const float32x4_t b0 = vld1q_f32(g->beta + cb), b1 = vld1q_f32(g->beta + cb + 4);
        for (int q = 0; q < nb; q += 4) {
            float32x4_t a00 = b0, a01 = b1, a10 = b0, a11 = b1, a20 = b0, a21 = b1, a30 = b0, a31 = b1;
            const float *w = g->gt + cb;
            for (int ci = 0; ci < C; ci += 4, w += 4 * C) {
                const float32x4_t w0_0 = vld1q_f32(w), w1_0 = vld1q_f32(w + 4),
                                  w0_1 = vld1q_f32(w + C), w1_1 = vld1q_f32(w + C + 4),
                                  w0_2 = vld1q_f32(w + 2 * C), w1_2 = vld1q_f32(w + 2 * C + 4),
                                  w0_3 = vld1q_f32(w + 3 * C), w1_3 = vld1q_f32(w + 3 * C + 4);
                const float32x4_t xa = vld1q_f32(&x2[q][ci]), xb = vld1q_f32(&x2[q + 1][ci]),
                                  xc = vld1q_f32(&x2[q + 2][ci]), xd = vld1q_f32(&x2[q + 3][ci]);
                GMA4(a00, a01, xa, w); GMA4(a10, a11, xb, w); GMA4(a20, a21, xc, w); GMA4(a30, a31, xd, w);
            }
            float *px0 = x + (size_t)(p + q) * C, *px1 = px0 + C, *px2 = px1 + C, *px3 = px2 + C;
            vst1q_f32(px0 + cb, gdn_finish(vld1q_f32(px0 + cb), a00, inverse)); vst1q_f32(px0 + cb + 4, gdn_finish(vld1q_f32(px0 + cb + 4), a01, inverse));
            vst1q_f32(px1 + cb, gdn_finish(vld1q_f32(px1 + cb), a10, inverse)); vst1q_f32(px1 + cb + 4, gdn_finish(vld1q_f32(px1 + cb + 4), a11, inverse));
            vst1q_f32(px2 + cb, gdn_finish(vld1q_f32(px2 + cb), a20, inverse)); vst1q_f32(px2 + cb + 4, gdn_finish(vld1q_f32(px2 + cb + 4), a21, inverse));
            vst1q_f32(px3 + cb, gdn_finish(vld1q_f32(px3 + cb), a30, inverse)); vst1q_f32(px3 + cb + 4, gdn_finish(vld1q_f32(px3 + cb + 4), a31, inverse));
        }
    }
}

static void gdn_rows(float *x, const gdn_t *g, int inverse, int p0, int p1) {
    const int C = g->c;
    float x2[16][256];
    int p = p0;
    while (p + 4 <= p1) { int nb = (p1 - p) / 4 * 4; if (nb > 16) nb = 16; gdn_batch(x, g, inverse, p, nb, x2); p += nb; }
    for (; p < p1; p++) {          /* pixels restants (moins de 4) */
        float *px = x + (size_t)p * C;
        for (int i = 0; i < C; i++) x2[0][i] = px[i] * px[i];
        for (int cb = 0; cb < C; cb += 8) {
            float32x4_t a0 = vld1q_f32(g->beta + cb), a1 = vld1q_f32(g->beta + cb + 4);
            const float *w = g->gt + cb;
            for (int ci = 0; ci < C; ci++, w += C) {
                const float s = x2[0][ci];
                a0 = vmlaq_n_f32(a0, vld1q_f32(w), s); a1 = vmlaq_n_f32(a1, vld1q_f32(w + 4), s);
            }
            vst1q_f32(px + cb, gdn_finish(vld1q_f32(px + cb), a0, inverse)); vst1q_f32(px + cb + 4, gdn_finish(vld1q_f32(px + cb + 4), a1, inverse));
        }
    }
}

typedef struct { float *x; const gdn_t *g; int inverse; } gjob_t;
static void gdn_w(void *a, int lo, int hi) { gjob_t *j = a; gdn_rows(j->x, j->g, j->inverse, lo, hi); }
static void gdn(float *x, const gdn_t *g, int npix, int inverse) {
    PROF_BEGIN;
    gjob_t j = { x, g, inverse };
    par_for(npix, gdn_w, &j);
    PROF_END(P_GDN);
}

static void pad_copy(const float *src, int h, int w, int c, int p, float *dst) {
    PROF_BEGIN;
    const int wp = w + 2 * p;
    memset(dst, 0, (size_t)(h + 2 * p) * wp * c * 4);
    for (int y = 0; y < h; y++) memcpy(dst + ((size_t)(y + p) * wp + p) * c, src + (size_t)y * w * c, (size_t)w * c * 4);
    PROF_END(P_PAD);
}

/* ---- codage entropique rANS (probabilites 16 bits, tables du modele CompressAI) ---- */
typedef struct { uint8_t *ptr; uint32_t x; } enc_t;
static void rput(enc_t *e, uint32_t start, uint32_t freq) {
    uint32_t x = e->x, xmax = ((RANS_L >> PROB_BITS) << 8) * freq;
    while (x >= xmax) { *--e->ptr = (uint8_t)x; x >>= 8; }
    e->x = ((x / freq) << PROB_BITS) + (x % freq) + start;
}

static int entropy_encode(const int32_t *sym, uint8_t *out, int cap) {
    PROF_BEGIN;
    const int NS = M * 16;
    uint8_t *tmp = xmalloc(cap), *end = tmp + cap;
    enc_t e = { end, RANS_L };
    for (int i = NS - 1; i >= 0; i--) {
        const int c = i / 16;
        const int32_t *cd = cdf + (size_t)c * CDFL;
        const int maxv = cdflen[c] - 2;
        int v = sym[i] - offs[c]; uint32_t raw = 0; int esc = 0;
        if (v < 0) { raw = (uint32_t)(-2 * v - 1); v = maxv; esc = 1; }
        else if (v >= maxv) { raw = (uint32_t)(2 * (v - maxv)); v = maxv; esc = 1; }
        if (esc) { if (raw > 65535) { fprintf(stderr, "symbole hors plage\n"); raw = 65535; } rput(&e, raw, 1); }
        rput(&e, (uint32_t)cd[v], (uint32_t)(cd[v + 1] - cd[v]));
    }
    e.ptr -= 4; e.ptr[0] = e.x; e.ptr[1] = e.x >> 8; e.ptr[2] = e.x >> 16; e.ptr[3] = e.x >> 24;
    int n = (int)(end - e.ptr);
    memcpy(out, e.ptr, n); free(tmp);
    PROF_END(P_RANS);
    return n;
}

static void entropy_decode(const uint8_t *buf, int32_t *sym) {
    PROF_BEGIN;
    const int NS = M * 16;
    const uint8_t *p = buf;
    uint32_t x = p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); p += 4;
    for (int i = 0; i < NS; i++) {
        const int c = i / 16;
        const int32_t *cd = cdf + (size_t)c * CDFL;
        const int maxv = cdflen[c] - 2;
        uint32_t cum = x & ((1u << PROB_BITS) - 1);
        int v = 0; while (v < maxv && (uint32_t)cd[v + 1] <= cum) v++;
        uint32_t start = cd[v], freq = cd[v + 1] - cd[v];
        x = freq * (x >> PROB_BITS) + cum - start;
        while (x < RANS_L) x = (x << 8) | *p++;
        int val;
        if (v == maxv) {
            uint32_t raw = x & ((1u << PROB_BITS) - 1);
            x = x >> PROB_BITS;
            while (x < RANS_L) x = (x << 8) | *p++;
            val = (raw & 1) ? -(int)((raw + 1) / 2) : maxv + (int)(raw / 2);
        } else val = v;
        sym[i] = val + offs[c];
    }
    PROF_END(P_RANS);
}

/* ---- code Acetone branchable ---- */
#if (defined(USE_ACETONE_ENC) || defined(USE_ACETONE_DEC)) && !defined(STUB_ACETONE)
extern void ga_forward(const float *entree, float **sortie);   /* 3x64x64 (CHW, 0..1) -> M x4x4 (CHW) */
extern void gs_forward(const float *entree, float **sortie);   /* M x4x4 (CHW) -> 3x64x64 (CHW) */
#endif

/* ---- chemin int8 : poids et entrees 8 bits (QAT), accumulation 32 bits, GDN en flottant ----
   Calcul identique a la "fausse quantification" de affiner_qat.py :
   sortie = biais + (somme entree_int8 * poids_int8) * (echelle_entree * echelle_poids[canal]) */
typedef struct { int8_t *w, *wk; float *sc; float inv; float *invc; int cin, cinp, cout; } qlayer_t;   /* invc : 1/echelle par canal d'entree (fichier QI8B) */
static qlayer_t ql[8];
static int Q8 = 0;    /* 0 = float | 1 = int8 par couche (QI8A, 8 couches) | 2 = int8 par canal d'entree (QI8B : g_a couches 1 a 3 ; conv0 et g_s en flottant) */
static int KS8 = 1;   /* 1 = noyau 8 bits (vmull.s8 + vpadal), 0 = noyau 16 bits (vmlal.s16) ; BALLE_KERNEL=s16 pour l'ancien */
static int8_t *pad0q, *p1q, *p2q, *p3q, *q0q, *q1q, *q2q, *q3q;

static void load_int8(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "impossible d'ouvrir %s\n", path); exit(1); }
    char mg[4]; int32_t n;
    if (fread(mg, 1, 4, f) != 4 || fread(&n, 4, 1, f) != 1) { fprintf(stderr, "fichier int8 invalide\n"); exit(1); }
    const int pc = !memcmp(mg, "QI8B", 4);                 /* par canal : n = 3 couches (g_a 1 a 3) */
    if (!pc && !(!memcmp(mg, "QI8A", 4) && n == 8)) { fprintf(stderr, "fichier int8 invalide\n"); exit(1); }
    if (pc && n != 3) { fprintf(stderr, "QI8B : 3 couches attendues\n"); exit(1); }
    for (int k = 0; k < n; k++) {
        const int i = pc ? k + 1 : k;                      /* indice de couche : 0..3 encodeur, 4..7 decodeur */
        int32_t h[3];
        if (fread(h, 4, 3, f) != 3) { fprintf(stderr, "fichier int8 tronque\n"); exit(1); }
        if (pc) { ql[i].invc = readf(f, h[1]); ql[i].inv = 0; }
        else if (fread(&ql[i].inv, 4, 1, f) != 1) { fprintf(stderr, "fichier int8 tronque\n"); exit(1); }
        const layer_t *L = i < 4 ? &ga[i] : &gs[i - 4];
        if (h[0] != L->cin || h[2] != L->cout || h[1] % 4 || h[1] < h[0]) { fprintf(stderr, "couche %d : dimensions int8 incoherentes avec weights.bin\n", i); exit(1); }
        if (h[2] % 8) { fprintf(stderr, "couche %d : sorties non multiples de 8\n", i); exit(1); }
        if (pc && h[1] % 8) { fprintf(stderr, "couche %d : entrees non multiples de 8\n", i); exit(1); }
        ql[i].cin = h[0]; ql[i].cinp = h[1]; ql[i].cout = h[2];
        ql[i].sc = readf(f, h[2]);
        size_t nw = (size_t)K * K * h[1] * h[2];
        ql[i].w = xmalloc(nw);
        if (fread(ql[i].w, 1, nw, f) != nw) { fprintf(stderr, "fichier int8 tronque\n"); exit(1); }
        for (size_t j = 0; j < nw; j++) if (ql[i].w[j] == -128) KS8 = 0;   /* le noyau 8 bits suppose des poids dans [-127, 127] */
        /* reorganisation pour le noyau 8 bits : par prise (ky,kx), par bloc de 8 sorties, par groupe de 4 entrees,
           32 octets = 4 vecteurs de 8 : [paire A, sorties 0-3], [A, sorties 4-7], [paire B, 0-3], [B, 4-7] ;
           dans un vecteur, case l = (sortie l/2, entree l%2 de la paire) */
        ql[i].wk = xmalloc(nw);
        for (int t = 0; t < K * K; t++) for (int b = 0; b < h[2] / 8; b++) for (int g = 0; g < h[1] / 4; g++) {
            int8_t *d = ql[i].wk + (((size_t)t * (h[2] / 8) + b) * (h[1] / 4) + g) * 32;
            for (int v = 0; v < 4; v++) for (int l = 0; l < 8; l++) {
                int co = b * 8 + (v & 1) * 4 + l / 2, ci = g * 4 + (v >> 1) * 2 + (l & 1);
                d[v * 8 + l] = ql[i].w[((size_t)t * h[1] + ci) * h[2] + co];
            }
        }
    }
    fclose(f);
    p1q = xmalloc((size_t)36 * 36 * N); p2q = xmalloc((size_t)20 * 20 * N); p3q = xmalloc((size_t)12 * 12 * N);
    if (!pc) {
        pad0q = xmalloc((size_t)68 * 68 * 4);
        q0q = xmalloc((size_t)6 * 6 * M);
        q1q = xmalloc((size_t)10 * 10 * N); q2q = xmalloc((size_t)18 * 18 * N); q3q = xmalloc((size_t)34 * 34 * N);
    }
    Q8 = pc ? 2 : 1;
}

/* ces fonctions sont des macros : les accumulateurs restent dans des registres NEON */
#define LD4(p) ({ int32_t v_; memcpy(&v_, (p), 4); vget_low_s16(vmovl_s8(vreinterpret_s8_s32(vdup_n_s32(v_)))); })
#define QMAC(L) \
    a00 = vmlal_lane_s16(a00, wl##L, x0, L); a01 = vmlal_lane_s16(a01, wh##L, x0, L); \
    a10 = vmlal_lane_s16(a10, wl##L, x1, L); a11 = vmlal_lane_s16(a11, wh##L, x1, L); \
    a20 = vmlal_lane_s16(a20, wl##L, x2, L); a21 = vmlal_lane_s16(a21, wh##L, x2, L); \
    a30 = vmlal_lane_s16(a30, wl##L, x3, L); a31 = vmlal_lane_s16(a31, wh##L, x3, L);
#define QGROUP(w_, i0_, i1_, i2_, i3_, ci_, cout_) do { \
    const int8_t *wq_ = (w_) + (size_t)(ci_) * (cout_); \
    int16x8_t t0 = vmovl_s8(vld1_s8(wq_)), t1 = vmovl_s8(vld1_s8(wq_ + (cout_))), \
              t2 = vmovl_s8(vld1_s8(wq_ + 2 * (cout_))), t3 = vmovl_s8(vld1_s8(wq_ + 3 * (cout_))); \
    int16x4_t wl0 = vget_low_s16(t0), wh0 = vget_high_s16(t0), wl1 = vget_low_s16(t1), wh1 = vget_high_s16(t1), \
              wl2 = vget_low_s16(t2), wh2 = vget_high_s16(t2), wl3 = vget_low_s16(t3), wh3 = vget_high_s16(t3); \
    int16x4_t x0 = LD4((i0_) + (ci_)), x1 = LD4((i1_) + (ci_)), x2 = LD4((i2_) + (ci_)), x3 = LD4((i3_) + (ci_)); \
    QMAC(0) QMAC(1) QMAC(2) QMAC(3) } while (0)
/* noyau 8 bits : 4 pixels x 8 sorties x 4 entrees = 128 MAC en 24 instructions de calcul.
   Produit 8x8 -> 16 bits : deux produits par case (|p| <= 127*127, somme <= 32258) puis somme par paires dans 32 bits. */
#define SPIX(A0, A1, ip_, ci_) do { \
    int8x8_t xa_ = vreinterpret_s8_s16(vld1_dup_s16((const int16_t *)((ip_) + (ci_)))), \
             xb_ = vreinterpret_s8_s16(vld1_dup_s16((const int16_t *)((ip_) + (ci_) + 2))); \
    int16x8_t t0_ = vmlal_s8(vmull_s8(wA0, xa_), wB0, xb_), t1_ = vmlal_s8(vmull_s8(wA1, xa_), wB1, xb_); \
    A0 = vpadalq_s16(A0, t0_); A1 = vpadalq_s16(A1, t1_); } while (0)
#define SGROUP(wk_, i0_, i1_, i2_, i3_, ci_) do { \
    const int8_t *wq_ = (wk_) + (size_t)(ci_) * 8; \
    int8x8_t wA0 = vld1_s8(wq_), wA1 = vld1_s8(wq_ + 8), wB0 = vld1_s8(wq_ + 16), wB1 = vld1_s8(wq_ + 24); \
    SPIX(a00, a01, i0_, ci_); SPIX(a10, a11, i1_, ci_); SPIX(a20, a21, i2_, ci_); SPIX(a30, a31, i3_, ci_); } while (0)
#define QSTORE(o_, A0, A1) do { \
    vst1q_f32((o_), vaddq_f32(bz0, vmulq_f32(vcvtq_f32_s32(A0), sc0))); \
    vst1q_f32((o_) + 4, vaddq_f32(bz1, vmulq_f32(vcvtq_f32_s32(A1), sc1))); } while (0)
#define QZERO int32x4_t a00 = vdupq_n_s32(0), a01 = a00, a10 = a00, a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00

typedef struct { const int8_t *inp; const layer_t *L; const qlayer_t *Q; int hin, win; float *out; } qjob_t;

static void convq_rows(const qjob_t *J, int y0, int y1) {
    const layer_t *L = J->L; const qlayer_t *Q = J->Q;
    const int cinp = Q->cinp, cout = Q->cout, wp = J->win + 4, ow = J->win / 2;
    for (int cb = 0; cb < cout; cb += 8) {
        const float32x4_t bz0 = vld1q_f32(L->b + cb), bz1 = vld1q_f32(L->b + cb + 4),
                          sc0 = vld1q_f32(Q->sc + cb), sc1 = vld1q_f32(Q->sc + cb + 4);
        for (int y = y0; y < y1; y++)
        for (int x0p = 0; x0p < ow; x0p += 4) {
            QZERO;
            for (int ky = 0; ky < K; ky++) for (int kx = 0; kx < K; kx++) {
                const int8_t *i0 = J->inp + (size_t)((2 * y + ky) * wp + 2 * x0p + kx) * cinp;
                const int8_t *i1 = i0 + 2 * cinp, *i2 = i1 + 2 * cinp, *i3 = i2 + 2 * cinp;
                if (KS8) {
                    const int8_t *wk = Q->wk + ((size_t)(ky * K + kx) * (cout / 8) + cb / 8) * (cinp / 4) * 32;
                    for (int ci = 0; ci < cinp; ci += 4) SGROUP(wk, i0, i1, i2, i3, ci);
                } else {
                    const int8_t *w = Q->w + (size_t)(ky * K + kx) * cinp * cout + cb;
                    for (int ci = 0; ci < cinp; ci += 4) QGROUP(w, i0, i1, i2, i3, ci, cout);
                }
            }
            float *o = J->out + (size_t)(y * ow + x0p) * cout + cb;
            QSTORE(o, a00, a01); o += cout; QSTORE(o, a10, a11); o += cout;
            QSTORE(o, a20, a21); o += cout; QSTORE(o, a30, a31);
        }
    }
}
static void convq_w(void *a, int lo, int hi) { convq_rows((const qjob_t *)a, lo, hi); }
static void convq(const int8_t *inp, const layer_t *L, const qlayer_t *Q, int hin, int win, float *out) {
    PROF_BEGIN;
    qjob_t j = { inp, L, Q, hin, win, out };
    par_for(hin / 2, convq_w, &j);
    PROF_END(P_CONV);
}

static void deconvq_rows(const qjob_t *J, int y0, int y1) {
    const layer_t *L = J->L; const qlayer_t *Q = J->Q;
    const int cin = Q->cinp, cout = Q->cout, wp = J->win + 2, ow = 2 * J->win;
    for (int cb = 0; cb < cout; cb += 8) {
        const float32x4_t bz0 = vld1q_f32(L->b + cb), bz1 = vld1q_f32(L->b + cb + 4),
                          sc0 = vld1q_f32(Q->sc + cb), sc1 = vld1q_f32(Q->sc + cb + 4);
        for (int oy = y0; oy < y1; oy++)
        for (int px = 0; px < 2; px++)
        for (int x0p = 0; x0p < J->win; x0p += 4) {
            QZERO;
            for (int ky = oy & 1; ky < K; ky += 2) {
                const int iy = (oy + 2 - ky) / 2;
                for (int kx = px; kx < K; kx += 2) {
                    const int sx = (px + 2 - kx) / 2;
                    const int8_t *i0 = J->inp + (size_t)((iy + 1) * wp + (x0p + sx + 1)) * cin;
                    const int8_t *i1 = i0 + cin, *i2 = i1 + cin, *i3 = i2 + cin;
                    if (KS8) {
                        const int8_t *wk = Q->wk + ((size_t)(ky * K + kx) * (cout / 8) + cb / 8) * (cin / 4) * 32;
                        for (int ci = 0; ci < cin; ci += 4) SGROUP(wk, i0, i1, i2, i3, ci);
                    } else {
                        const int8_t *w = Q->w + (size_t)(ky * K + kx) * cin * cout + cb;
                        for (int ci = 0; ci < cin; ci += 4) QGROUP(w, i0, i1, i2, i3, ci, cout);
                    }
                }
            }
            float *o = J->out + (size_t)(oy * ow + px + 2 * x0p) * cout + cb;
            const size_t d = (size_t)2 * cout;
            QSTORE(o, a00, a01); o += d; QSTORE(o, a10, a11); o += d;
            QSTORE(o, a20, a21); o += d; QSTORE(o, a30, a31);
        }
    }
}
static void deconvq_w(void *a, int lo, int hi) { deconvq_rows((const qjob_t *)a, lo, hi); }
static void deconvq(const int8_t *inp, const layer_t *L, const qlayer_t *Q, int hin, int win, float *out) {
    PROF_BEGIN;
    qjob_t j = { inp, L, Q, hin, win, out };
    par_for(2 * hin, deconvq_w, &j);
    PROF_END(P_CONV);
}

/* quantification int8 (arrondi au plus proche, egalite vers le pair, comme torch.round) + bordure de zeros */
static void pad_quant(const float *src, int h, int w, int c, int p, int8_t *dst, float inv) {
    PROF_BEGIN;
    const int wp = w + 2 * p;
    const float32x4_t vinv = vdupq_n_f32(inv), magic = vdupq_n_f32(12582912.0f);
    const int32x4_t hi = vdupq_n_s32(127), lo = vdupq_n_s32(-127);
    memset(dst, 0, (size_t)(h + 2 * p) * wp * c);
    for (int y = 0; y < h; y++) {
        const float *s = src + (size_t)y * w * c;
        int8_t *d = dst + ((size_t)(y + p) * wp + p) * c;
        for (int k = 0; k < w * c; k += 8) {
            int32x4_t i0 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(vsubq_f32(vaddq_f32(vmulq_f32(vld1q_f32(s + k), vinv), magic), magic)), hi), lo);
            int32x4_t i1 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(vsubq_f32(vaddq_f32(vmulq_f32(vld1q_f32(s + k + 4), vinv), magic), magic)), hi), lo);
            vst1_s8(d + k, vmovn_s16(vcombine_s16(vmovn_s32(i0), vmovn_s32(i1))));
        }
    }
    PROF_END(P_PAD);
}
/* idem avec une echelle par canal (inv[c], c = canal NHWC) : N est un multiple de 8, donc 8 valeurs consecutives ont des canaux consecutifs */
static void pad_quant_pc(const float *src, int h, int w, int c, int p, int8_t *dst, const float *invc) {
    PROF_BEGIN;
    const int wp = w + 2 * p;
    const float32x4_t magic = vdupq_n_f32(12582912.0f);
    const int32x4_t hi = vdupq_n_s32(127), lo = vdupq_n_s32(-127);
    memset(dst, 0, (size_t)(h + 2 * p) * wp * c);
    for (int y = 0; y < h; y++) {
        const float *s = src + (size_t)y * w * c;
        int8_t *d = dst + ((size_t)(y + p) * wp + p) * c;
        for (int px = 0; px < w; px++)
            for (int k = 0; k < c; k += 8) {
                const float *sk = s + (size_t)px * c + k;
                int32x4_t i0 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(vsubq_f32(vaddq_f32(vmulq_f32(vld1q_f32(sk), vld1q_f32(invc + k)), magic), magic)), hi), lo);
                int32x4_t i1 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(vsubq_f32(vaddq_f32(vmulq_f32(vld1q_f32(sk + 4), vld1q_f32(invc + k + 4)), magic), magic)), hi), lo);
                vst1_s8(d + (size_t)px * c + k, vmovn_s16(vcombine_s16(vmovn_s32(i0), vmovn_s32(i1))));
            }
    }
    PROF_END(P_PAD);
}
static int8_t q8(float v, float inv) { long r = lrintf(v * inv); return (int8_t)(r > 127 ? 127 : (r < -127 ? -127 : r)); }

/* ---- buffers de travail ---- */
static float *pad0, *a1, *p1, *a2, *p2, *a3, *p3, *yq;
static float *q0, *d1, *q1, *d2, *q2, *d3, *q3, *xhat;
static void alloc_buffers(void) {
    pad0 = xmalloc((size_t)68 * 68 * 3 * 4);
    a1 = xmalloc((size_t)32 * 32 * N * 4); p1 = xmalloc((size_t)36 * 36 * N * 4);
    a2 = xmalloc((size_t)16 * 16 * N * 4); p2 = xmalloc((size_t)20 * 20 * N * 4);
    a3 = xmalloc((size_t)8 * 8 * N * 4);   p3 = xmalloc((size_t)12 * 12 * N * 4);
    yq = xmalloc((size_t)16 * M * 4);
    q0 = xmalloc((size_t)6 * 6 * M * 4);
    d1 = xmalloc((size_t)8 * 8 * N * 4);   q1 = xmalloc((size_t)10 * 10 * N * 4);
    d2 = xmalloc((size_t)16 * 16 * N * 4); q2 = xmalloc((size_t)18 * 18 * N * 4);
    d3 = xmalloc((size_t)32 * 32 * N * 4); q3 = xmalloc((size_t)34 * 34 * N * 4);
    xhat = xmalloc((size_t)64 * 64 * 8 * 4);
}

#ifdef STUB_ACETONE
/* Faux export Acetone pour tester le branchement : meme reseau, mais appele avec les formats Acetone (CHW). */
static float *stub_y, *stub_x;
__attribute__((unused)) static void stub_ga(const float *in, float **out) {
    memset(pad0, 0, (size_t)68 * 68 * 3 * 4);
    for (int y = 0; y < IMG; y++) for (int x = 0; x < IMG; x++) for (int c = 0; c < 3; c++)
        pad0[((size_t)(y + 2) * 68 + x + 2) * 3 + c] = in[((size_t)c * IMG + y) * IMG + x];
    conv_s2(pad0, &ga[0], 64, 64, a1); gdn(a1, &gda[0], 32 * 32, 0); pad_copy(a1, 32, 32, N, 2, p1);
    conv_s2(p1, &ga[1], 32, 32, a2);   gdn(a2, &gda[1], 16 * 16, 0); pad_copy(a2, 16, 16, N, 2, p2);
    conv_s2(p2, &ga[2], 16, 16, a3);   gdn(a3, &gda[2], 8 * 8, 0);   pad_copy(a3, 8, 8, N, 2, p3);
    conv_s2(p3, &ga[3], 8, 8, yq);
    if (!stub_y) stub_y = xmalloc((size_t)M * 16 * 4);
    for (int c = 0; c < M; c++) for (int p = 0; p < 16; p++) stub_y[c * 16 + p] = yq[(size_t)p * M + c];
    *out = stub_y;
}
__attribute__((unused)) static void stub_gs(const float *in, float **out) {
    memset(q0, 0, (size_t)6 * 6 * M * 4);
    for (int p = 0; p < 16; p++) for (int c = 0; c < M; c++)
        q0[((size_t)((p / 4) + 1) * 6 + (p % 4) + 1) * M + c] = in[c * 16 + p];
    deconv_s2(q0, &gs[0], 4, 4, d1);   gdn(d1, &gds[0], 8 * 8, 1);   pad_copy(d1, 8, 8, N, 1, q1);
    deconv_s2(q1, &gs[1], 8, 8, d2);   gdn(d2, &gds[1], 16 * 16, 1); pad_copy(d2, 16, 16, N, 1, q2);
    deconv_s2(q2, &gs[2], 16, 16, d3); gdn(d3, &gds[2], 32 * 32, 1); pad_copy(d3, 32, 32, N, 1, q3);
    deconv_s2(q3, &gs[3], 32, 32, xhat);
    if (!stub_x) stub_x = xmalloc((size_t)3 * IMG * IMG * 4);
    for (int p = 0; p < IMG * IMG; p++) for (int c = 0; c < 3; c++) stub_x[(size_t)c * IMG * IMG + p] = xhat[(size_t)p * 8 + c];
    *out = stub_x;
}
#define ga_forward stub_ga
#define gs_forward stub_gs
#endif

static int encode_image(const uint8_t *img, uint8_t *out, int32_t *sym) {
    PHASE = 0;
#ifdef USE_ACETONE_ENC
    static float xin[3 * IMG * IMG];
    float *yo = NULL;
    for (int y = 0; y < IMG; y++) for (int x = 0; x < IMG; x++) for (int c = 0; c < 3; c++)
        xin[((size_t)c * IMG + y) * IMG + x] = img[((size_t)y * IMG + x) * 3 + c] / 255.0f;
    ga_forward(xin, &yo);
    for (int c = 0; c < M; c++) for (int p = 0; p < 16; p++)
        sym[c * 16 + p] = (int32_t)nearbyintf(yo[c * 16 + p] - medians[c]);
#else
    if (Q8 == 2) {   /* conv0 en flottant (entree exacte), couches 1 a 3 en int8 par canal d'entree */
        memset(pad0, 0, (size_t)68 * 68 * 3 * 4);
        for (int y = 0; y < IMG; y++) for (int x = 0; x < IMG; x++) for (int c = 0; c < 3; c++)
            pad0[((size_t)(y + 2) * 68 + x + 2) * 3 + c] = img[((size_t)y * IMG + x) * 3 + c] / 255.0f;
        conv_s2(pad0, &ga[0], 64, 64, a1); gdn(a1, &gda[0], 32 * 32, 0); pad_quant_pc(a1, 32, 32, N, 2, p1q, ql[1].invc);
        convq(p1q, &ga[1], &ql[1], 32, 32, a2);   gdn(a2, &gda[1], 16 * 16, 0); pad_quant_pc(a2, 16, 16, N, 2, p2q, ql[2].invc);
        convq(p2q, &ga[2], &ql[2], 16, 16, a3);   gdn(a3, &gda[2], 8 * 8, 0);   pad_quant_pc(a3, 8, 8, N, 2, p3q, ql[3].invc);
        convq(p3q, &ga[3], &ql[3], 8, 8, yq);
        for (int c = 0; c < M; c++) for (int p = 0; p < 16; p++)
            sym[c * 16 + p] = (int32_t)nearbyintf(yq[(size_t)p * M + c] - medians[c]);
        return entropy_encode(sym, out, 1 << 16);
    }
    if (Q8) {
        memset(pad0q, 0, (size_t)68 * 68 * 4);
        for (int y = 0; y < IMG; y++) for (int x = 0; x < IMG; x++) for (int c = 0; c < 3; c++)
            pad0q[((size_t)(y + 2) * 68 + x + 2) * 4 + c] = q8(img[((size_t)y * IMG + x) * 3 + c] / 255.0f, ql[0].inv);
        convq(pad0q, &ga[0], &ql[0], 64, 64, a1); gdn(a1, &gda[0], 32 * 32, 0); pad_quant(a1, 32, 32, N, 2, p1q, ql[1].inv);
        convq(p1q, &ga[1], &ql[1], 32, 32, a2);   gdn(a2, &gda[1], 16 * 16, 0); pad_quant(a2, 16, 16, N, 2, p2q, ql[2].inv);
        convq(p2q, &ga[2], &ql[2], 16, 16, a3);   gdn(a3, &gda[2], 8 * 8, 0);   pad_quant(a3, 8, 8, N, 2, p3q, ql[3].inv);
        convq(p3q, &ga[3], &ql[3], 8, 8, yq);
        for (int c = 0; c < M; c++) for (int p = 0; p < 16; p++)
            sym[c * 16 + p] = (int32_t)nearbyintf(yq[(size_t)p * M + c] - medians[c]);
        return entropy_encode(sym, out, 1 << 16);
    }
    memset(pad0, 0, (size_t)68 * 68 * 3 * 4);
    for (int y = 0; y < IMG; y++) for (int x = 0; x < IMG; x++) for (int c = 0; c < 3; c++)
        pad0[((size_t)(y + 2) * 68 + x + 2) * 3 + c] = img[((size_t)y * IMG + x) * 3 + c] / 255.0f;
    conv_s2(pad0, &ga[0], 64, 64, a1); gdn(a1, &gda[0], 32 * 32, 0); pad_copy(a1, 32, 32, N, 2, p1);
    conv_s2(p1, &ga[1], 32, 32, a2);   gdn(a2, &gda[1], 16 * 16, 0); pad_copy(a2, 16, 16, N, 2, p2);
    conv_s2(p2, &ga[2], 16, 16, a3);   gdn(a3, &gda[2], 8 * 8, 0);   pad_copy(a3, 8, 8, N, 2, p3);
    conv_s2(p3, &ga[3], 8, 8, yq);
    for (int c = 0; c < M; c++) for (int p = 0; p < 16; p++)
        sym[c * 16 + p] = (int32_t)nearbyintf(yq[(size_t)p * M + c] - medians[c]);
#endif
    return entropy_encode(sym, out, 1 << 16);
}

static void decode_image(const uint8_t *buf, int32_t *sym) {
    PHASE = 1;
    entropy_decode(buf, sym);
#ifdef USE_ACETONE_DEC
    static float *yin;
    float *xo = NULL;
    if (!yin) yin = xmalloc((size_t)M * 16 * 4);
    for (int c = 0; c < M; c++) for (int p = 0; p < 16; p++) yin[c * 16 + p] = (float)sym[c * 16 + p] + medians[c];
    gs_forward(yin, &xo);
    for (int p = 0; p < IMG * IMG; p++) for (int c = 0; c < 3; c++) xhat[(size_t)p * 8 + c] = xo[(size_t)c * IMG * IMG + p];
#else
    if (Q8 == 1) {
        memset(q0q, 0, (size_t)6 * 6 * M);
        for (int p = 0; p < 16; p++) for (int c = 0; c < M; c++)
            q0q[((size_t)((p / 4) + 1) * 6 + (p % 4) + 1) * M + c] = q8((float)sym[c * 16 + p] + medians[c], ql[4].inv);
        deconvq(q0q, &gs[0], &ql[4], 4, 4, d1);   gdn(d1, &gds[0], 8 * 8, 1);   pad_quant(d1, 8, 8, N, 1, q1q, ql[5].inv);
        deconvq(q1q, &gs[1], &ql[5], 8, 8, d2);   gdn(d2, &gds[1], 16 * 16, 1); pad_quant(d2, 16, 16, N, 1, q2q, ql[6].inv);
        deconvq(q2q, &gs[2], &ql[6], 16, 16, d3); gdn(d3, &gds[2], 32 * 32, 1); pad_quant(d3, 32, 32, N, 1, q3q, ql[7].inv);
        deconvq(q3q, &gs[3], &ql[7], 32, 32, xhat);
        return;
    }
    memset(q0, 0, (size_t)6 * 6 * M * 4);
    for (int p = 0; p < 16; p++) for (int c = 0; c < M; c++)
        q0[((size_t)((p / 4) + 1) * 6 + (p % 4) + 1) * M + c] = (float)sym[c * 16 + p] + medians[c];
    deconv_s2(q0, &gs[0], 4, 4, d1);   gdn(d1, &gds[0], 8 * 8, 1);   pad_copy(d1, 8, 8, N, 1, q1);
    deconv_s2(q1, &gs[1], 8, 8, d2);   gdn(d2, &gds[1], 16 * 16, 1); pad_copy(d2, 16, 16, N, 1, q2);
    deconv_s2(q2, &gs[2], 16, 16, d3); gdn(d3, &gds[2], 32 * 32, 1); pad_copy(d3, 32, 32, N, 1, q3);
    deconv_s2(q3, &gs[3], 32, 32, xhat);
#endif
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s weights.bin images.bin N sortie.csv [check.bin|-] [recon.bin]\n", argv[0]); return 1; }
    { const char *e = getenv("BALLE_THREADS"); NT = e ? atoi(e) : 1; if (NT < 1) NT = 1; if (NT > 2) NT = 2; }
    load_weights(argv[1]); alloc_buffers();
    { const char *g = getenv("BALLE_GDN"); GDN_FAST = !(g && !strcmp(g, "exact")); const char *pf = getenv("BALLE_PROFILE"); PROF = pf && *pf && *pf != '0'; }
    printf("fils de calcul : %d | GDN : %s%s\n", NT, GDN_FAST ? "rapide (1/sqrt NEON)" : "exacte", PROF ? " | chronometrage par etape" : "");
    { const char *e = getenv("BALLE_INT8"); if (e && *e) {
        const char *k = getenv("BALLE_KERNEL"); int veut8 = !(k && !strcmp(k, "s16"));
        load_int8(e);
        if (!veut8) KS8 = 0;
        printf("noyaux int8 : %s | produit : %s\n", e, KS8 ? "8 bits (vmull.s8 + vpadal)" : "16 bits (vmlal.s16)"); } }
#ifdef USE_ACETONE_ENC
    printf("encodeur : code Acetone (ga_forward)\n");
#else
    printf("encodeur : implementation de reference (balle.c)\n");
#endif
#ifdef USE_ACETONE_DEC
    printf("decodeur : code Acetone (gs_forward)\n");
#else
    printf("decodeur : implementation de reference (balle.c)\n");
#endif
    int n = atoi(argv[3]);
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) { fprintf(stderr, "impossible d'ouvrir %s\n", argv[2]); return 1; }
    uint8_t *imgs = xmalloc((size_t)n * IMG * IMG * 3);
    if (fread(imgs, IMG * IMG * 3, n, fi) != (size_t)n) { fprintf(stderr, "images.bin trop court\n"); return 1; }
    fclose(fi);
    FILE *fo = fopen(argv[4], "w");
    fprintf(fo, "idx,bytes,psnr,enc_ms,dec_ms\n");
    /* option : enregistre toutes les images reconstruites (uint8 RGB 64x64) pour les visualiser sur le PC */
    FILE *fr = (argc > 6 && strcmp(argv[6], "-")) ? fopen(argv[6], "wb") : NULL;
    uint8_t *rbuf = xmalloc((size_t)IMG * IMG * 3);
    uint8_t *stream = xmalloc(1 << 16);
    int32_t *sym = xmalloc((size_t)M * 16 * 4), *sym2 = xmalloc((size_t)M * 16 * 4);
    double s_bytes = 0, s_psnr = 0, s_enc = 0, s_dec = 0; int rt_err = 0;
    double c_psc = 0, c_psnr = 0, c_ss7 = 0, c_ssg = 0, c_p7 = 0, c_pg = 0, enc_max = 0;   /* metriques du concours (image reconstruite en 8 bits) */
    uint8_t *rec8 = xmalloc((size_t)IMG * IMG * 3);
    double t_debut = now_ms();
    for (int i = 0; i < n; i++) {
        const uint8_t *img = imgs + (size_t)i * IMG * IMG * 3;
        double t0 = now_ms(); int nb = encode_image(img, stream, sym);
        double t1 = now_ms(); decode_image(stream, sym2);
        double t2 = now_ms();
        for (int k = 0; k < M * 16; k++) if (sym[k] != sym2[k]) { rt_err++; break; }
        double se = 0;
        for (int p = 0; p < IMG * IMG; p++) for (int c = 0; c < 3; c++) {
            float v = xhat[(size_t)p * 8 + c]; v = v < 0 ? 0 : (v > 1 ? 1 : v);
            double d = v - img[(size_t)p * 3 + c] / 255.0; se += d * d;
        }
        double mse = se / (IMG * IMG * 3); if (mse < 1e-10) mse = 1e-10;
        double psnr = -10 * log10(mse);
        for (int p = 0; p < IMG * IMG; p++) for (int c = 0; c < 3; c++) {
            float v = xhat[(size_t)p * 8 + c]; v = v < 0 ? 0 : (v > 1 ? 1 : v);
            rec8[(size_t)p * 3 + c] = (uint8_t)(v * 255.0f + 0.5f);
        }
        { const double p8 = metr_psnr(img, rec8, IMG * IMG * 3), a7 = metr_ssim(img, rec8, IMG, IMG, 0), ag = metr_ssim(img, rec8, IMG, IMG, 1);
          c_psc += metr_psnr_canaux(img, rec8, IMG * IMG); c_psnr += p8; c_ss7 += a7; c_ssg += ag; c_p7 += p8 * a7; c_pg += p8 * ag; if (t1 - t0 > enc_max) enc_max = t1 - t0; }
        fprintf(fo, "%d,%d,%.4f,%.3f,%.3f\n", i, nb, psnr, t1 - t0, t2 - t1);
        if (fr) {
            for (int p = 0; p < IMG * IMG; p++) for (int c = 0; c < 3; c++) {
                float v = xhat[(size_t)p * 8 + c]; v = v < 0 ? 0 : (v > 1 ? 1 : v);
                rbuf[(size_t)p * 3 + c] = (uint8_t)(v * 255.0f + 0.5f);
            }
            fwrite(rbuf, 1, (size_t)IMG * IMG * 3, fr);
        }
        s_bytes += nb; s_psnr += psnr; s_enc += t1 - t0; s_dec += t2 - t1;
        if ((i + 1) % 5 == 0 || i + 1 == n) {            /* progression, affichee tout de suite meme dans un tube ssh */
            double ecoule = (now_ms() - t_debut) / 1000.0;
            printf("  image %d/%d | %.0f s ecoulees | reste environ %.0f s | derniere : %d octets, %.2f dB\n",
                   i + 1, n, ecoule, ecoule / (i + 1) * (n - i - 1), nb, psnr);
            fflush(stdout);
        }
        if (i == 0 && argc > 5) {                       /* comparaison avec la reference PyTorch/numpy */
            FILE *fc = fopen(argv[5], "rb");
            if (fc) {
                int32_t *rs = xmalloc((size_t)M * 16 * 4); float *rx = xmalloc((size_t)IMG * IMG * 3 * 4);
                if (fread(rs, 4, (size_t)M * 16, fc) == (size_t)M * 16 && fread(rx, 4, (size_t)IMG * IMG * 3, fc) == (size_t)IMG * IMG * 3) {
                    int diff = 0; for (int k = 0; k < M * 16; k++) diff += rs[k] != sym[k];
                    double mx = 0;
                    for (int p = 0; p < IMG * IMG; p++) for (int c = 0; c < 3; c++) {
                        float v = xhat[(size_t)p * 8 + c]; v = v < 0 ? 0 : (v > 1 ? 1 : v);
                        double d = fabs(v - rx[(size_t)p * 3 + c]); if (d > mx) mx = d;
                    }
                    printf("VERIF image 0 : %d symboles differents sur %d | ecart max image reconstruite %.2e\n", diff, M * 16, mx);
                }
                fclose(fc);
            }
        }
    }
    fclose(fo);
    if (fr) fclose(fr);
    printf("%d images | octets moy %.1f | %.3f bpp | taux %.1f:1 | PSNR moy %.2f dB | compression %.1f ms | decompression %.1f ms | aller-retour entropique : %s\n",
           n, s_bytes / n, s_bytes / n * 8 / (IMG * IMG), IMG * IMG * 24 / (s_bytes / n * 8), s_psnr / n, s_enc / n, s_dec / n,
           rt_err ? "ERREUR" : "OK");
    {   /* tableau des metriques du concours */
        long np = 0; double kb_f32, kb_i8 = -1;
        for (int i = 0; i < 4; i++) {
            np += (long)K * K * ga[i].cin * ga[i].cout + ga[i].cout;
            const int co = i == 3 ? 3 : gs[i].cout;                    /* la derniere couche du decodeur a 3 sorties reelles (8 avec le bourrage) */
            np += (long)K * K * gs[i].cin * co + co;
            if (i < 3) np += 2 * ((long)N * N + N);                    /* GDN : gamma et beta, encodeur et decodeur */
        }
        kb_f32 = np * 4.0 / 1024.0;
        if (Q8 == 2) {   /* g_a couches 1 a 3 sur 1 octet par poids (+ echelles), le reste en float32 */
            double o = np * 4.0;
            for (int i = 1; i < 4; i++) o -= 3.0 * K * K * ga[i].cin * ga[i].cout - 4.0 * ga[i].cout;
            kb_i8 = o / 1024.0;
        } else if (Q8) {
            double o = 0;
            for (int i = 0; i < 8; i++) { const int co = i == 7 ? 3 : ql[i].cout; o += (double)K * K * ql[i].cin * co + 8.0 * co; }   /* poids 1 octet ; biais et echelles 4 octets */
            o += 4.0 * 6 * ((double)N * N + N);                        /* GDN en float32 */
            kb_i8 = o / 1024.0;
        }
        printf("\n==================== RESULTATS (%d images 64x64, mesures sur la carte) ====================\n", n);
        printf("Configuration : codec balle.c | %s | %d fil(s) | GDN %s\n", Q8 == 2 ? "g_a int8 par canal (conv0 et g_s float)" : Q8 ? "poids int8 (QAT)" : "float32", NT, GDN_FAST ? "rapide" : "exacte");
        printf("%-32s %-14s %s\n", "Metrique", "Valeur", "Ce qui est mesure");
        printf("%-32s %-14s %s\n", "--------------------------------", "--------------", "------------------------------------------------------------");
        char v[32];
        snprintf(v, sizeof v, "%.3f s", s_enc / n / 1000.0);   printf("%-32s %-14s %s\n", "Duree de compression (moyenne)", v, "par image : image brute -> octets compresses (encodeur + codage rANS)");
        snprintf(v, sizeof v, "%.3f s", enc_max / 1000.0);     printf("%-32s %-14s %s\n", "Duree de compression (maximum)", v, "idem, image la plus lente");
        snprintf(v, sizeof v, "%.2f %%", 100.0 * s_bytes / n / (IMG * IMG * 3)); printf("%-32s %-14s %s\n", "Taux de compression", v, "octets compresses / 12288 octets (image brute 64x64x3), moyenne");
        snprintf(v, sizeof v, "%.2f dB", c_psnr / n);          printf("%-32s %-14s %s\n", "PSNR", v, "image d'origine contre image decompressee (8 bits), moyenne");
        snprintf(v, sizeof v, "%.4f", c_ss7 / n);              printf("%-32s %-14s %s\n", "SSIM (fenetre 7x7)", v, "idem, SSIM a fenetre uniforme 7x7 (reglage skimage), moyenne");
        snprintf(v, sizeof v, "%.4f", c_ssg / n);              printf("%-32s %-14s %s\n", "SSIM (gaussienne 11x11)", v, "idem, SSIM a fenetre gaussienne 11x11 (reglage pytorch_msssim), moyenne");
        snprintf(v, sizeof v, "%.2f", (c_psc / n) * (c_ssg / n)); printf("%-32s %-14s %s\n", "SCORE OFFICIEL PSNR x SSIM", v, "produit des moyennes : PSNR moyen (3 canaux, uint8) x SSIM gaussien moyen (pytorch_msssim, data_range 1)");
        snprintf(v, sizeof v, "%.2f dB", c_psc / n);           printf("%-32s %-14s %s\n", "PSNR (moyenne des 3 canaux)", v, "PSNR de chaque canal RVB puis moyenne, moyenne sur les images");
        snprintf(v, sizeof v, "%.2f", (c_psnr / n) * (c_ssg / n)); printf("%-32s %-14s %s\n", "Variante : PSNR global x SSIM", v, "produit des moyennes avec le PSNR calcule sur la MSE des 3 canaux reunis");
        snprintf(v, sizeof v, "%.2f", c_p7 / n);               printf("%-32s %-14s %s\n", "PSNR x SSIM (SSIM 7x7)", v, "moyenne sur les images du produit PSNR x SSIM");
        snprintf(v, sizeof v, "%.2f", c_pg / n);               printf("%-32s %-14s %s\n", "PSNR x SSIM (SSIM gaussienne)", v, "moyenne sur les images du produit PSNR x SSIM");
        snprintf(v, sizeof v, "%ld", np);                      printf("%-32s %-14s %s\n", "Nombre de parametres", v, "poids et biais des 8 convolutions + parametres GDN (hors tables d'entropie)");
        snprintf(v, sizeof v, "%.0f kB", kb_f32);              printf("%-32s %-14s %s\n", "Memoire du modele (float32)", v, "parametres x 4 octets");
        if (kb_i8 >= 0) { snprintf(v, sizeof v, "%.0f kB", kb_i8); printf("%-32s %-14s %s\n", "Memoire du modele (int8)", v, "poids int8 la ou applicable ; le reste, biais, echelles et GDN en float32"); }
        else printf("%-32s %-14s %s\n", "Memoire du modele (int8)", "non mesuree", "lancer avec BALLE_INT8=int8.bin");
        printf("Aller-retour entropique (octets -> symboles) : %s\n", rt_err ? "ERREUR" : "OK");
        printf("==========================================================================================\n");
    }
    if (PROF) {
        const char *nom[P_NB] = { "convolutions", "GDN", "bordures / quantification", "codage rANS" };
        printf("chronometrage par etape (ms par image, %d images)\n  %-28s %12s %14s\n", n, "etape", "compression", "decompression");
        double tc = 0, td = 0;
        for (int k = 0; k < P_NB; k++) {
            printf("  %-28s %12.1f %14.1f\n", nom[k], prof[0][k] / n, prof[1][k] / n);
            tc += prof[0][k] / n; td += prof[1][k] / n;
        }
        printf("  %-28s %12.1f %14.1f   (reste : %.1f / %.1f ms hors etapes mesurees)\n", "total mesure", tc, td, s_enc / n - tc, s_dec / n - td);
    }
    return rt_err != 0;
}
