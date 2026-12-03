/* rans_enc.c : codage entropique rANS autonome pour la chaine de l'equipe (locod-cpu + FPGA).
   Entree : les latents flottants rendus par la carte (latents_flux.bin : N images x n canaux actifs x 16 valeurs, float32).
   Sortie : les octets compresses de chaque image (codeur identique a celui de balle.c : probabilites 16 bits, tables du modele
   CompressAI, echappement pour les symboles hors table).
   Usage :
     rans_enc enc tables.bin latents_flux.bin N octets_flux.bin     (sur la carte : mesure aussi la duree par image)
     rans_enc dec tables.bin octets_flux.bin N symboles_flux.bin    (sur PC : relit les octets, ecrit les symboles int32)
   octets_flux.bin : pour chaque image, uint16 longueur + octets (la longueur n'est qu'un conteneur de fichier, elle n'est pas comptee dans le taux).
   Compilation : $CC -O3 -std=gnu11 rans_enc.c -o rans_enc -lm */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define PROB_BITS 16
#define RANS_L (1u << 23)
#define NPIX 16

static int M, CDFL, NA;
static int32_t *idx, *offs, *cdflen, *cdf;
static float *medians;

static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "memoire insuffisante\n"); exit(1); } return p; }
static void lire(void *p, size_t sz, size_t n, FILE *f) { if (fread(p, sz, n, f) != n) { fprintf(stderr, "fichier tronque\n"); exit(1); } }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static void charge_tables(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "impossible d'ouvrir %s\n", path); exit(1); }
    char mg[4]; int32_t h[3];
    lire(mg, 1, 4, f);
    if (memcmp(mg, "RAN1", 4)) { fprintf(stderr, "%s n'est pas un fichier de tables RAN1 (export_tables.py)\n", path); exit(1); }
    lire(h, 4, 3, f); M = h[0]; CDFL = h[1]; NA = h[2];
    idx = xmalloc(NA * 4); medians = xmalloc(M * 4); offs = xmalloc(M * 4); cdflen = xmalloc(M * 4); cdf = xmalloc((size_t)M * CDFL * 4);
    lire(idx, 4, NA, f); lire(medians, 4, M, f); lire(offs, 4, M, f); lire(cdflen, 4, M, f); lire(cdf, 4, (size_t)M * CDFL, f);
    fclose(f);
    for (int j = 0; j < NA; j++) if (idx[j] < 0 || idx[j] >= M) { fprintf(stderr, "canal actif %d hors plage\n", idx[j]); exit(1); }
}

typedef struct { uint8_t *ptr; uint32_t x; } enc_t;
static void rput(enc_t *e, uint32_t start, uint32_t freq) {
    uint32_t x = e->x, xmax = ((RANS_L >> PROB_BITS) << 8) * freq;
    while (x >= xmax) { *--e->ptr = (uint8_t)x; x >>= 8; }
    e->x = ((x / freq) << PROB_BITS) + (x % freq) + start;
}

static int nhors = 0;
/* sym : M*16 symboles (arrondi de y - mediane). Ecrit dans out, renvoie la taille. tmp : tampon de travail de cap octets. */
static int encode_sym(const int32_t *sym, uint8_t *out, uint8_t *tmp, int cap) {
    uint8_t *end = tmp + cap;
    enc_t e = { end, RANS_L };
    for (int i = M * NPIX - 1; i >= 0; i--) {
        const int c = i / NPIX;
        const int32_t *cd = cdf + (size_t)c * CDFL;
        const int maxv = cdflen[c] - 2;
        int v = sym[i] - offs[c]; uint32_t raw = 0; int esc = 0;
        if (v < 0) { raw = (uint32_t)(-2 * v - 1); v = maxv; esc = 1; }
        else if (v >= maxv) { raw = (uint32_t)(2 * (v - maxv)); v = maxv; esc = 1; }
        if (esc) { if (raw > 65535) { nhors++; raw = 65535; } rput(&e, raw, 1); }
        rput(&e, (uint32_t)cd[v], (uint32_t)(cd[v + 1] - cd[v]));
    }
    e.ptr -= 4; e.ptr[0] = e.x; e.ptr[1] = e.x >> 8; e.ptr[2] = e.x >> 16; e.ptr[3] = e.x >> 24;
    int n = (int)(end - e.ptr);
    memcpy(out, e.ptr, n);
    return n;
}

static void decode_sym(const uint8_t *buf, int32_t *sym) {
    const uint8_t *p = buf;
    uint32_t x = p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); p += 4;
    for (int i = 0; i < M * NPIX; i++) {
        const int c = i / NPIX;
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
}

int main(int argc, char **argv) {
    if (argc != 6 || (strcmp(argv[1], "enc") && strcmp(argv[1], "dec"))) {
        fprintf(stderr, "usage : %s enc tables.bin latents.bin N octets.bin | %s dec tables.bin octets.bin N symboles.bin\n", argv[0], argv[0]);
        return 1;
    }
    const int enc = !strcmp(argv[1], "enc");
    const int N = atoi(argv[4]);
    charge_tables(argv[2]);
    FILE *fi = fopen(argv[3], "rb"), *fo = fopen(argv[5], "wb");
    if (!fi || !fo) { fprintf(stderr, "impossible d'ouvrir %s ou %s\n", argv[3], argv[5]); return 1; }
    const int NS = M * NPIX, CAP = NS * 4 + 64;
    int32_t *sym = xmalloc(NS * 4);
    if (enc) {
        float *y = xmalloc((size_t)NA * NPIX * 4);
        uint8_t *tmp = xmalloc(CAP), *out = xmalloc(CAP);
        double *tms = xmalloc(N * sizeof(double)), ttot = 0, tmax = 0; long btot = 0; int bmax = 0;
        /* lecture de tous les latents en memoire d'abord : la duree mesuree ne contient que symboles + rANS (pas de disque) */
        float *all = xmalloc((size_t)N * NA * NPIX * 4);
        lire(all, 4, (size_t)N * NA * NPIX, fi);
        for (int k = 0; k < N; k++) {
            memcpy(y, all + (size_t)k * NA * NPIX, (size_t)NA * NPIX * 4);
            double t0 = now_ms();
            memset(sym, 0, NS * 4);                                   /* canaux inactifs = mediane = symbole 0 */
            for (int j = 0; j < NA; j++) {
                const int c = idx[j]; const float m = medians[c];
                for (int p = 0; p < NPIX; p++) sym[c * NPIX + p] = (int32_t)nearbyintf(y[j * NPIX + p] - m);   /* arrondi pair, comme torch.round */
            }
            int n = encode_sym(sym, out, tmp, CAP);
            double dt = now_ms() - t0;
            tms[k] = dt; ttot += dt; if (dt > tmax) tmax = dt;
            btot += n; if (n > bmax) bmax = n;
            uint16_t L = (uint16_t)n; fwrite(&L, 2, 1, fo); fwrite(out, 1, n, fo);
        }
        printf("rans_enc : %d images, %d canaux actifs sur %d\n", N, NA, M);
        printf("duree symboles + rANS : moyenne %.3f ms, maximum %.3f ms par image\n", ttot / N, tmax);
        printf("octets compresses     : moyenne %.1f (%.2f %% de 12288), maximum %d\n", (double)btot / N, 100.0 * btot / N / 12288.0, bmax);
        printf("symboles hors table   : %d\n", nhors);
    } else {
        uint8_t *buf = xmalloc(CAP + 8);
        for (int k = 0; k < N; k++) {
            uint16_t L;
            lire(&L, 2, 1, fi);
            memset(buf, 0, CAP + 8);
            lire(buf, 1, L, fi);
            decode_sym(buf, sym);
            fwrite(sym, 4, NS, fo);
        }
        printf("rans_enc dec : %d images relues\n", N);
    }
    fclose(fi); fclose(fo);
    return 0;
}
