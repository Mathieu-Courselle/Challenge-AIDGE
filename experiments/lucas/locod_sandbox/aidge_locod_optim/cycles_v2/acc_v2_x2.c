/* Accelerateur v2 (partie FPGA seule) : mesure de cycles avec Bambu (voir mesure_v2.sh).
 * Une tuile = 64 canaux de sortie x 4x4 pixels de conv2, sur les 128 canaux d'entree.
 * Entree : 11x11 pixels, rangee pixel par pixel, 4 canaux par mot (32 mots par pixel).
 * Poids  : 64 canaux, gardes dans 8 banques (canaux o = 8j + b dans la banque b), charges une fois.
 * Chaque iteration lit 1 mot d'entree et 1 mot par banque : 8 canaux x 4 produits = 32 MAC. */
#define CIN    128
#define OT     4
#define IT     (2 * OT + 3)
#define CW     (CIN / 4)               /* mots de 4 canaux par pixel           */
#define X_MOTS (IT * IT * CW)          /* 3872 mots d'entree                   */
#define CA     64                      /* canaux de sortie par accelerateur    */
#define NBQ    8                       /* banques = canaux en parallele        */
#define NG     (CA / NBQ)              /* groupes de 8 canaux                  */
#define BQ_MOTS (NG * 25 * CW)         /* 6400 mots par banque                 */
#define W_MOTS (CA * 25 * CW)          /* 51200 mots de poids                  */

struct param_v2  { int charger_poids; int x[X_MOTS]; int w[W_MOTS]; };
struct result_v2 { int acc[CA * OT * OT]; };

#define OCT(v, n) ((signed char)((v) >> (8 * (n))))
#define DOT4(a, b) (OCT(a, 0) * OCT(b, 0) + OCT(a, 1) * OCT(b, 1) + OCT(a, 2) * OCT(b, 2) + OCT(a, 3) * OCT(b, 3))

/* Corps de l'accelerateur, instancie pour chaque accelerateur avec ses propres banques */
#define ACCEL_V2(NOM, B0, B1, B2, B3, B4, B5, B6, B7)                                              \
static int B0[BQ_MOTS], B1[BQ_MOTS], B2[BQ_MOTS], B3[BQ_MOTS], B4[BQ_MOTS], B5[BQ_MOTS], B6[BQ_MOTS], B7[BQ_MOTS]; \
void NOM(struct param_v2 *p, struct result_v2 *r) {                                                \
    int xl[X_MOTS];                                                                                \
    int i, j, k, cw, px, oy, ox, ky, kx;                                                           \
    for (i = 0; i < X_MOTS; i++) xl[i] = p->x[i];                                                  \
    if (p->charger_poids)                                                                          \
        for (j = 0; j < NG; j++)                                                                   \
            for (i = 0; i < 25 * CW; i++) {                                                        \
                int d = j * 25 * CW + i, s = (j * NBQ) * 25 * CW + i;                              \
                B0[d] = p->w[s];               B1[d] = p->w[s + 25 * CW];                          \
                B2[d] = p->w[s + 2 * 25 * CW]; B3[d] = p->w[s + 3 * 25 * CW];                      \
                B4[d] = p->w[s + 4 * 25 * CW]; B5[d] = p->w[s + 5 * 25 * CW];                      \
                B6[d] = p->w[s + 6 * 25 * CW]; B7[d] = p->w[s + 7 * 25 * CW];                      \
            }                                                                                      \
    for (px = 0; px < OT * OT; px++) {                                                             \
        oy = px >> 2; ox = px & 3;                                                                 \
        for (j = 0; j < NG; j++) {                                                                 \
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;                    \
            int wi = j * 25 * CW;                                                                  \
            for (ky = 0; ky < 5; ky++)                                                             \
                for (kx = 0; kx < 5; kx++) {                                                       \
                    int xi = ((2 * oy + ky) * IT + 2 * ox + kx) * CW;                              \
                    for (cw = 0; cw < CW; cw += 2) {                                                  \
                        int xv = xl[xi + cw], xu = xl[xi + cw + 1];                                                      \
                        s0 += DOT4(xv, B0[wi]) + DOT4(xu, B0[wi + 1]); s1 += DOT4(xv, B1[wi]) + DOT4(xu, B1[wi + 1]);                            \
                        s2 += DOT4(xv, B2[wi]) + DOT4(xu, B2[wi + 1]); s3 += DOT4(xv, B3[wi]) + DOT4(xu, B3[wi + 1]);                            \
                        s4 += DOT4(xv, B4[wi]) + DOT4(xu, B4[wi + 1]); s5 += DOT4(xv, B5[wi]) + DOT4(xu, B5[wi + 1]);                            \
                        s6 += DOT4(xv, B6[wi]) + DOT4(xu, B6[wi + 1]); s7 += DOT4(xv, B7[wi]) + DOT4(xu, B7[wi + 1]);                            \
                        wi += 2;                                                                      \
                    }                                                                              \
                }                                                                                  \
            k = (j * NBQ) * OT * OT + px;                                                          \
            r->acc[k] = s0;               r->acc[k + OT * OT] = s1;                                \
            r->acc[k + 2 * OT * OT] = s2; r->acc[k + 3 * OT * OT] = s3;                            \
            r->acc[k + 4 * OT * OT] = s4; r->acc[k + 5 * OT * OT] = s5;                            \
            r->acc[k + 6 * OT * OT] = s6; r->acc[k + 7 * OT * OT] = s7;                            \
        }                                                                                          \
    }                                                                                              \
}

ACCEL_V2(conv2_fpga_0, ba0, ba1, ba2, ba3, ba4, ba5, ba6, ba7)

static struct param_v2  P_T;
static struct result_v2 R_T;
int sim_top(void) {
    int i, s = 0; unsigned v = 12345u;
    for (i = 0; i < X_MOTS; i++) { v = v * 1103515245u + 12345u; P_T.x[i] = (int)v; }
    for (i = 0; i < W_MOTS; i++) { v = v * 1103515245u + 12345u; P_T.w[i] = (int)v; }
    P_T.charger_poids = 1; conv2_fpga_0(&P_T, &R_T);
#if NB_APPELS > 1
    P_T.charger_poids = 0; conv2_fpga_0(&P_T, &R_T);
#endif
    for (i = 0; i < CA * OT * OT; i++) s = s * 31 + R_T.acc[i];
    return s;
}
