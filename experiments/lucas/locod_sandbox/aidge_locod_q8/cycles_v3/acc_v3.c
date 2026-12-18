/* Accelerateur v3 seul (copie de ga_locod_core.c, AVEC_FPGA == 3) pour la simulation au cycle pres. */
#define CIN    192
#define OT     4
#define IT     (2 * OT + 3)
#define CW     (CIN / 4)
#define CH     (CW / 2)
#define X_MOTS (IT * IT * CW)
#define CA     80
#define NBQ    16
#define NG     (CA / NBQ)
#define BH_MOTS (NG * 25 * CH)
#define W_MOTS (CA * 25 * CW)
struct param_v2  { int charger_poids; int x[X_MOTS]; int w[W_MOTS]; };
struct result_v2 { int acc[CA * OT * OT]; };
#define OCT(v, n) ((signed char)((v) >> (8 * (n))))
#define DOT4(a, b) (OCT(a, 0) * OCT(b, 0) + OCT(a, 1) * OCT(b, 1) + OCT(a, 2) * OCT(b, 2) + OCT(a, 3) * OCT(b, 3))
#define D4(A0, A1, B0, B1, E, O, W) (DOT4(A0, E[W]) + DOT4(A1, E[W + 1]) + DOT4(B0, O[W]) + DOT4(B1, O[W + 1]))
static int xe3[X_MOTS / 2], xo3[X_MOTS / 2];
#define MEM_BANQUE(b) static int pe##b[BH_MOTS], po##b[BH_MOTS];
MEM_BANQUE(0) MEM_BANQUE(1) MEM_BANQUE(2) MEM_BANQUE(3) MEM_BANQUE(4) MEM_BANQUE(5) MEM_BANQUE(6) MEM_BANQUE(7)
MEM_BANQUE(8) MEM_BANQUE(9) MEM_BANQUE(10) MEM_BANQUE(11) MEM_BANQUE(12) MEM_BANQUE(13) MEM_BANQUE(14) MEM_BANQUE(15)
#define CHARGE(b) pe##b[d] = p->w[s + (b) * 25 * CW]; po##b[d] = p->w[s + (b) * 25 * CW + 1];
#define ACCU(b) s##b += D4(a0, a1, b0, b1, pe##b, po##b, wi);
#define RANGE_ACC(b) r->acc[k + (b) * OT * OT] = s##b;
void conv2_fpga_0(struct param_v2 *p, struct result_v2 *r) {
    int i, j, k, c, px, oy, ox, ky, kx;
    for (i = 0; i < X_MOTS / 2; i++) { xe3[i] = p->x[2 * i]; xo3[i] = p->x[2 * i + 1]; }
    if (p->charger_poids)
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
