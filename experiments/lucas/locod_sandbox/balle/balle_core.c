/*
 * Codeur g_a de Balle (bmshj2018-factorized, qualite 3) reparti CPU / FPGA avec LoCod.
 * Fichier GENERE par gen_balle_locod.py a partir de balle_core.c : modifier balle_core.c.
 *
 *  image 64x64 RGB (uint8)
 *   -> conv0 5x5/2 (3->128)  + GDN       CPU, flottant
 *   -> conv2 5x5/2 (128->128)            FPGA, int8 x int8 -> int32, par tuiles
 *   -> GDN                               CPU, flottant
 *   -> conv4 5x5/2 (128->128)            FPGA
 *   -> GDN                               CPU
 *   -> conv6 5x5/2 (128->192)            FPGA
 *   -> latents y : 192 x 4 x 4           (a arrondir puis coder en entropie)
 *
 * Accelerateur : une tuile = TO canaux de sortie x (OT x OT) pixels, sur les CIN canaux d'entree.
 * NB_ACC exemplaires identiques travaillent en parallele (fonctions conv_tile_0, conv_tile_1, ...).
 *
 * Regles LoCod : les mots-cles lus par locod.sh n'apparaissent que dans les vrais appels du main.
 * Compilation sans LoCod (verification sur PC) : gcc -DSANS_LOCOD -O2 balle_locod.c -lm
 */
#ifndef LOCOD_FPGA
#ifndef SANS_LOCOD
#include "locod.h"
#endif
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#endif //LOCOD_FPGA

#define CIN    128                 /* canaux d'entree des 3 convolutions accelerees     */
#define TO     16                  /* canaux de sortie par tuile                         */
#define OT     4                   /* tuile de sortie OT x OT                            */
#define IT     (2 * OT + 3)        /* tuile d'entree correspondante (noyau 5, pas 2)     */
#define X_MOTS (CIN * IT * IT / 4) /* entree : 4 octets int8 par mot de 32 bits          */
#define W_MOTS (TO * CIN * 25 / 4) /* poids  : 4 octets int8 par mot de 32 bits          */
#define W_CANAL (CIN * 25 / 4)     /* mots de poids par canal de sortie                  */
#define W_BANQUE (TO / 4 * CIN * 25) /* octets par banque de poids (4 banques)           */
#define NB_ACC 4                   /* accelerateurs identiques en parallele              */

/* ======================= Partie FPGA (vue par Bambu) ======================= */
/* charger_poids = 1 : relire les poids en DDR ; 0 : reutiliser ceux deja dans l'accelerateur */
struct param_conv  { int charger_poids; int x[X_MOTS]; int w[W_MOTS]; };
struct result_conv { int acc[TO * OT * OT]; };

/* wa..wd : 4 banques de poids (canaux de sortie 4g, 4g+1, 4g+2, 4g+3), conservees entre deux appels.
   Ce sont 4 tableaux globaux distincts : Bambu en fait 4 memoires lisibles en parallele
   (avec des pointeurs en parametre, il les lisait l une apres l autre : 2,7 fois plus lent). */
static signed char wa[W_BANQUE], wb[W_BANQUE], wc[W_BANQUE], wd[W_BANQUE];
static void conv_tile_core(struct param_conv *p, struct result_conv *r) {
    signed char xl[CIN * IT * IT];   /* copie locale de la tuile d'entree (BRAM) */
    int i, j, og, oy, ox, ci, ky;

    /* 1) lecture des mots de 32 bits en DDR, depaquetage en octets signes */
    for (i = 0; i < X_MOTS; i++) {
        int v = p->x[i];
        xl[4 * i]     = (signed char)v;
        xl[4 * i + 1] = (signed char)(v >> 8);
        xl[4 * i + 2] = (signed char)(v >> 16);
        xl[4 * i + 3] = (signed char)(v >> 24);
    }
    if (p->charger_poids) {
        for (og = 0; og < TO / 4; og++)
            for (j = 0; j < W_CANAL; j++) {
                int b = og * CIN * 25 + 4 * j;
                int va = p->w[(4 * og) * W_CANAL + j],     vb = p->w[(4 * og + 1) * W_CANAL + j];
                int vc = p->w[(4 * og + 2) * W_CANAL + j], vd = p->w[(4 * og + 3) * W_CANAL + j];
                wa[b] = (signed char)va; wa[b + 1] = (signed char)(va >> 8); wa[b + 2] = (signed char)(va >> 16); wa[b + 3] = (signed char)(va >> 24);
                wb[b] = (signed char)vb; wb[b + 1] = (signed char)(vb >> 8); wb[b + 2] = (signed char)(vb >> 16); wb[b + 3] = (signed char)(vb >> 24);
                wc[b] = (signed char)vc; wc[b + 1] = (signed char)(vc >> 8); wc[b + 2] = (signed char)(vc >> 16); wc[b + 3] = (signed char)(vc >> 24);
                wd[b] = (signed char)vd; wd[b + 1] = (signed char)(vd >> 8); wd[b + 2] = (signed char)(vd >> 16); wd[b + 3] = (signed char)(vd >> 24);
            }
    }

    /* 2) convolution 5x5 pas 2 : 4 canaux de sortie a la fois, ligne de 5 deroulee
          (chaque valeur d'entree lue sert 4 fois ; les 4 banques de poids sont lues en parallele) */
    for (og = 0; og < TO / 4; og++)
        for (oy = 0; oy < OT; oy++)
            for (ox = 0; ox < OT; ox++) {
                int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                int xi = (2 * oy) * IT + 2 * ox, wi = og * CIN * 25;
                for (ci = 0; ci < CIN; ci++) {
                    for (ky = 0; ky < 5; ky++) {
                        int x0 = xl[xi], x1 = xl[xi + 1], x2 = xl[xi + 2], x3 = xl[xi + 3], x4 = xl[xi + 4];
                        a0 += wa[wi] * x0 + wa[wi + 1] * x1 + wa[wi + 2] * x2 + wa[wi + 3] * x3 + wa[wi + 4] * x4;
                        a1 += wb[wi] * x0 + wb[wi + 1] * x1 + wb[wi + 2] * x2 + wb[wi + 3] * x3 + wb[wi + 4] * x4;
                        a2 += wc[wi] * x0 + wc[wi + 1] * x1 + wc[wi + 2] * x2 + wc[wi + 3] * x3 + wc[wi + 4] * x4;
                        a3 += wd[wi] * x0 + wd[wi + 1] * x1 + wd[wi + 2] * x2 + wd[wi + 3] * x3 + wd[wi + 4] * x4;
                        xi += IT; wi += 5;
                    }
                    xi += IT * IT - 5 * IT;
                }
                r->acc[((4 * og)     * OT + oy) * OT + ox] = a0;
                r->acc[((4 * og + 1) * OT + oy) * OT + ox] = a1;
                r->acc[((4 * og + 2) * OT + oy) * OT + ox] = a2;
                r->acc[((4 * og + 3) * OT + oy) * OT + ox] = a3;
            }
}

/* Un exemplaire par accelerateur (locod.sh exige un nom de fonction different par accelerateur).
   Sur FPGA, chaque accelerateur a ses propres banques (un circuit par fonction). */
void conv_tile_0(struct param_conv *param, struct result_conv *result) {
    conv_tile_core(param, result);
}
void conv_tile_1(struct param_conv *param, struct result_conv *result) {
    conv_tile_core(param, result);
}
void conv_tile_2(struct param_conv *param, struct result_conv *result) {
    conv_tile_core(param, result);
}
void conv_tile_3(struct param_conv *param, struct result_conv *result) {
    conv_tile_core(param, result);
}

#ifndef LOCOD_FPGA
/* ======================= Partie CPU ======================= */
/*@@DONNEES@@*/

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* conv 5x5, pas 2, padding 2, flottant (couche 0 : 3 -> 128, 64x64 -> 32x32) */
static void conv0_float(const unsigned char *img, float *out) {
    static float x[3][64][64];
    int c, i, m, n, h, w;
    for (c = 0; c < 3; c++)
        for (m = 0; m < 64; m++)
            for (n = 0; n < 64; n++) x[c][m][n] = img[(c * 64 + m) * 64 + n] / 255.0f;
    for (c = 0; c < 128; c++)
        for (m = 0; m < 32; m++)
            for (n = 0; n < 32; n++) {
                float s = B0[c];
                for (i = 0; i < 3; i++)
                    for (h = 0; h < 5; h++) {
                        int r = 2 * m + h - 2;
                        if (r < 0 || r >= 64) continue;
                        for (w = 0; w < 5; w++) {
                            int q = 2 * n + w - 2;
                            if (q < 0 || q >= 64) continue;
                            s += W0[((c * 3 + i) * 5 + h) * 5 + w] * x[i][r][q];
                        }
                    }
                out[(c * 32 + m) * 32 + n] = s;
            }
}

/* GDN (128 canaux, HW pixels) puis quantification int8 dans un tampon avec 2 pixels de bord a 0 */
static void gdn_quant(const float *z, int H, const float *gamma, const float *beta,
                      float s_act, signed char *apad) {
    static float z2[128];
    int c, i, p, HW = H * H, P = H + 4;
    memset(apad, 0, 128 * P * P);
    for (p = 0; p < HW; p++) {
        for (i = 0; i < 128; i++) z2[i] = z[i * HW + p] * z[i * HW + p];
        for (c = 0; c < 128; c++) {
            const float *g = &gamma[c * 128];
            float n = beta[c];
            for (i = 0; i < 128; i++) n += g[i] * z2[i];
            {
                float q = rintf(z[c * HW + p] / sqrtf(n) / s_act);
                if (q > 127) q = 127; else if (q < -127) q = -127;
                apad[(c * P + p / H + 2) * P + p % H + 2] = (signed char)q;
            }
        }
    }
}

/* ---- Envoi des tuiles aux accelerateurs ---- */
static struct param_conv  P[NB_ACC];
static struct result_conv R[NB_ACC];

#ifdef SANS_LOCOD
static int mode_fpga = 0;
#else
static int mode_fpga = 1;
#endif

/* Hors du vrai FPGA (calcul CPU, simulation LoCod), les 4 "accelerateurs" partagent les memes
   banques de poids (variables globales du programme) : il faut alors les recharger a chaque tuile. */
static int poids_partages(void) {
#ifdef TARGET_sim
    return 1;
#else
    return !mode_fpga;
#endif
}

/* En mode CPU, chaque "accelerateur" garde aussi ses propres poids (variables static de conv_tile_k) */
static void (*const TUILE[NB_ACC])(struct param_conv *, struct result_conv *) =
    { conv_tile_0, conv_tile_1, conv_tile_2, conv_tile_3 };

static void lancer(int k) {
    if (!mode_fpga) {                      /* reference : la meme fonction sur le CPU */
        TUILE[k](&P[k], &R[k]);
        return;
    }
#ifndef SANS_LOCOD
    cp_param_and_result_to_accel_memory(&P[k], &R[k], k);
    start_accelerator(k);
#endif
}
static void attendre(int k) {
#ifndef SANS_LOCOD
    if (mode_fpga) wait_accelerator(&R[k], k);
#endif
    (void)k;
}

/* Convolution entiere d'une couche : entree apad [CIN][H+4][H+4] int8, sortie z [cout][H/2][H/2] */
static void conv_int8(const signed char *apad, int H, const signed char *wq, int cout,
                      const float *scale, const float *bias, float *z) {
    /* Accelerateur k : groupes de canaux g = j*NB_ACC + k ; il enchaine toutes les tuiles spatiales
       d'un groupe et ne recoit les poids qu'a la premiere (ng est un multiple de NB_ACC). */
    int OH = H / 2, P_ = H + 4, nt = OH / OT, ng = cout / TO;
    int j, s, k, ci, row;
    for (j = 0; j < ng / NB_ACC; j++)
      for (s = 0; s < nt * nt; s++) {
        int ty = s / nt, tx = s % nt;
        for (k = 0; k < NB_ACC; k++) {      /* preparer et lancer NB_ACC tuiles */
            int g = j * NB_ACC + k;
            signed char *xb = (signed char *)P[k].x;
            for (ci = 0; ci < CIN; ci++)
                for (row = 0; row < IT; row++)
                    memcpy(&xb[(ci * IT + row) * IT],
                           &apad[(ci * P_ + 2 * OT * ty + row) * P_ + 2 * OT * tx], IT);
            P[k].charger_poids = (s == 0) || poids_partages();
            if (P[k].charger_poids) memcpy(P[k].w, &wq[g * TO * CIN * 25], TO * CIN * 25);
            lancer(k);
        }
        for (k = 0; k < NB_ACC; k++) {      /* attendre et ranger les resultats */
            int g = j * NB_ACC + k, o, oy, ox;
            attendre(k);
            for (o = 0; o < TO; o++) {
                int c = g * TO + o;
                for (oy = 0; oy < OT; oy++)
                    for (ox = 0; ox < OT; ox++)
                        z[(c * OH + ty * OT + oy) * OH + tx * OT + ox] =
                            R[k].acc[(o * OT + oy) * OT + ox] * scale[c] + bias[c];
            }
        }
    }
}

/* Codeur complet ; renvoie les temps passes dans chaque partie */
static void encoder(const unsigned char *img, float *y, double *t_cpu, double *t_conv) {
    static float z0[128 * 32 * 32], z2[128 * 16 * 16], z4[128 * 8 * 8];
    static signed char a1[128 * 36 * 36], a3[128 * 20 * 20], a5[128 * 12 * 12];
    double t = now_s(), c = 0, v = 0;
    conv0_float(img, z0);
    gdn_quant(z0, 32, GAMMA1, BETA1, S_ACT[0], a1);     c += now_s() - t; t = now_s();
    conv_int8(a1, 32, W2Q, 128, SC2, B2, z2);               v += now_s() - t; t = now_s();
    gdn_quant(z2, 16, GAMMA3, BETA3, S_ACT[1], a3);     c += now_s() - t; t = now_s();
    conv_int8(a3, 16, W4Q, 128, SC4, B4, z4);               v += now_s() - t; t = now_s();
    gdn_quant(z4, 8, GAMMA5, BETA5, S_ACT[2], a5);      c += now_s() - t; t = now_s();
    conv_int8(a5, 8, W6Q, 192, SC6, B6, y);                 v += now_s() - t;
    *t_cpu = c; *t_conv = v;
}

static int verifier(const char *nom, const float *y, double t_cpu, double t_conv) {
    int i, diff = 0; float e = 0;
    for (i = 0; i < 192 * 16; i++) {
        float d = fabsf(y[i] - Y_REF[i]);
        if (d > e) e = d;
        if ((int)rintf(y[i]) != Y_HAT_REF[i]) diff++;
    }
    printf("%-14s : GDN+conv0 %7.1f ms | conv2/4/6 %7.1f ms | ecart max %.2e | latents differents %d / 3072\n",
           nom, 1e3 * t_cpu, 1e3 * t_conv, e, diff);
    return diff <= 3;   /* tolerance : quelques arrondis flottants differents du Python */
}

int main(void) {
    static float y_cpu[192 * 16];
#ifndef SANS_LOCOD
    static float y_fpga[192 * 16];
#endif
    double tc, tv;
    int ok;

    /* 1) tout sur le CPU (reference et mesure du temps CPU) */
    mode_fpga = 0;
    encoder(IMG, y_cpu, &tc, &tv);
    ok = verifier("tout CPU", y_cpu, tc, tv);

#ifndef SANS_LOCOD
    /* 2) convolutions sur les NB_ACC accelerateurs FPGA */
    if (init_locod(4) != 0) { printf("echec de l'initialisation LoCod\n"); return 1; }
    /* Premier appel de chaque accelerateur : reserve sa memoire partagee (calcul sur des zeros) */
    memset(P, 0, sizeof(P));
    FPGA(conv_tile_0, &P[0], &R[0], 0);
    FPGA(conv_tile_1, &P[1], &R[1], 1);
    FPGA(conv_tile_2, &P[2], &R[2], 2);
    FPGA(conv_tile_3, &P[3], &R[3], 3);
    wait_accelerator(&R[0], 0); wait_accelerator(&R[1], 1);
    wait_accelerator(&R[2], 2); wait_accelerator(&R[3], 3);

    mode_fpga = 1;
    encoder(IMG, y_fpga, &tc, &tv);
    ok = verifier("conv sur FPGA", y_fpga, tc, tv) && ok;
    {
        int i, same = 1;
        for (i = 0; i < 192 * 16; i++) if (y_fpga[i] != y_cpu[i]) same = 0;
        printf("Resultat FPGA identique bit a bit au CPU : %s\n", same ? "OUI" : "NON");
        ok = ok && same;
    }
    deinit_locod();
#endif
    printf("Verification : %s\n", ok ? "OK" : "ERREUR");
    return ok ? 0 : 1;
}
#endif //LOCOD_FPGA
