/* Variante : 4 mots d'entree par iteration (128 MAC). Entree et banques coupees en deux memoires
   (mots pairs / impairs) pour avoir 4 lectures par iteration avec des BRAM a 2 ports. */
#define CIN    128
#define OT     4
#define IT     (2 * OT + 3)
#define CW     (CIN / 4)
#define CH     (CW / 2)                /* mots par moitie                     */
#define X_MOTS (IT * IT * CW)
#define CA     64
#define NBQ    8
#define NG     (CA / NBQ)
#define BH_MOTS (NG * 25 * CH)         /* 3200 mots par demi-banque           */
#define W_MOTS (CA * 25 * CW)

struct param_v2  { int charger_poids; int x[X_MOTS]; int w[W_MOTS]; };
struct result_v2 { int acc[CA * OT * OT]; };

#define OCT(v, n) ((signed char)((v) >> (8 * (n))))
#define DOT4(a, b) (OCT(a, 0) * OCT(b, 0) + OCT(a, 1) * OCT(b, 1) + OCT(a, 2) * OCT(b, 2) + OCT(a, 3) * OCT(b, 3))
#define D4(XV0, XV1, XU0, XU1, E, O, W) (DOT4(XV0, E[W]) + DOT4(XV1, E[W + 1]) + DOT4(XU0, O[W]) + DOT4(XU1, O[W + 1]))

static int xe[X_MOTS / 2], xo[X_MOTS / 2];
static int e0[BH_MOTS], o0[BH_MOTS], e1[BH_MOTS], o1[BH_MOTS], e2[BH_MOTS], o2[BH_MOTS], e3[BH_MOTS], o3[BH_MOTS];
static int e4[BH_MOTS], o4[BH_MOTS], e5[BH_MOTS], o5[BH_MOTS], e6[BH_MOTS], o6[BH_MOTS], e7[BH_MOTS], o7[BH_MOTS];

void conv2_fpga_0(struct param_v2 *p, struct result_v2 *r) {
    int i, j, k, c, px, oy, ox, ky, kx;
    for (i = 0; i < X_MOTS / 2; i++) { xe[i] = p->x[2 * i]; xo[i] = p->x[2 * i + 1]; }
    if (p->charger_poids)
        for (j = 0; j < NG; j++)
            for (i = 0; i < 25 * CH; i++) {
                int d = j * 25 * CH + i, s = (j * NBQ) * 25 * CW + 2 * i;
                e0[d] = p->w[s];               o0[d] = p->w[s + 1];
                e1[d] = p->w[s + 25 * CW];     o1[d] = p->w[s + 25 * CW + 1];
                e2[d] = p->w[s + 50 * CW];     o2[d] = p->w[s + 50 * CW + 1];
                e3[d] = p->w[s + 75 * CW];     o3[d] = p->w[s + 75 * CW + 1];
                e4[d] = p->w[s + 100 * CW];    o4[d] = p->w[s + 100 * CW + 1];
                e5[d] = p->w[s + 125 * CW];    o5[d] = p->w[s + 125 * CW + 1];
                e6[d] = p->w[s + 150 * CW];    o6[d] = p->w[s + 150 * CW + 1];
                e7[d] = p->w[s + 175 * CW];    o7[d] = p->w[s + 175 * CW + 1];
            }
    for (px = 0; px < OT * OT; px++) {
        oy = px >> 2; ox = px & 3;
        for (j = 0; j < NG; j++) {
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
            int wi = j * 25 * CH;
            for (ky = 0; ky < 5; ky++)
                for (kx = 0; kx < 5; kx++) {
                    int xi = ((2 * oy + ky) * IT + 2 * ox + kx) * CH;
                    for (c = 0; c < CH; c += 2) {
                        int a0 = xe[xi + c], a1 = xe[xi + c + 1], b0 = xo[xi + c], b1 = xo[xi + c + 1];
                        s0 += D4(a0, a1, b0, b1, e0, o0, wi); s1 += D4(a0, a1, b0, b1, e1, o1, wi);
                        s2 += D4(a0, a1, b0, b1, e2, o2, wi); s3 += D4(a0, a1, b0, b1, e3, o3, wi);
                        s4 += D4(a0, a1, b0, b1, e4, o4, wi); s5 += D4(a0, a1, b0, b1, e5, o5, wi);
                        s6 += D4(a0, a1, b0, b1, e6, o6, wi); s7 += D4(a0, a1, b0, b1, e7, o7, wi);
                        wi += 2;
                    }
                }
            k = (j * NBQ) * OT * OT + px;
            r->acc[k] = s0;               r->acc[k + OT * OT] = s1;
            r->acc[k + 2 * OT * OT] = s2; r->acc[k + 3 * OT * OT] = s3;
            r->acc[k + 4 * OT * OT] = s4; r->acc[k + 5 * OT * OT] = s5;
            r->acc[k + 6 * OT * OT] = s6; r->acc[k + 7 * OT * OT] = s7;
        }
    }
}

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
