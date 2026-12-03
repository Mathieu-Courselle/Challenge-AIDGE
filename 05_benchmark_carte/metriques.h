/* metriques.h : metriques du concours calculees sur la carte (sans NEON, sans dependance).
   Images 64x64 RGB 8 bits entrelacees (R,G,B par pixel) ; valeurs ramenees dans [0, 1].
   - PSNR : 10 log10(1 / MSE), MSE moyenne sur les 3 canaux.
   - SSIM : moyenne sur les 3 canaux de la SSIM par fenetre (c1 = 0,01^2 ; c2 = 0,03^2), fenetres entierement dans l'image.
       fenetre 7x7 uniforme avec covariance d'echantillon  = reglage par defaut de skimage.metrics.structural_similarity ;
       fenetre gaussienne 11x11 sigma 1,5 sans correction  = reglage de pytorch_msssim. */
#ifndef METRIQUES_H
#define METRIQUES_H
#include <math.h>
#include <stdint.h>

static double metr_psnr(const uint8_t *a, const uint8_t *b, int n) {
    double se = 0;
    for (int i = 0; i < n; i++) { double d = (a[i] - b[i]) / 255.0; se += d * d; }
    double mse = se / n;
    return mse < 1e-10 ? 100.0 : -10.0 * log10(mse);
}

/* PSNR officiel du concours (reponse des organisateurs, 2026-12) : sur les uint8, PSNR de chaque canal R, V, B puis moyenne des 3 ;
   image identique : plafonne a 360 dB. */
static double metr_psnr_canaux(const uint8_t *a, const uint8_t *b, int npix) {
    double tot = 0;
    for (int c = 0; c < 3; c++) {
        double se = 0;
        for (int i = 0; i < npix; i++) { double d = (double)a[i * 3 + c] - (double)b[i * 3 + c]; se += d * d; }
        double mse = se / npix;
        tot += mse <= 0 ? 360.0 : 10.0 * log10(255.0 * 255.0 / mse);
    }
    return tot / 3.0;
}

static double metr_ssim(const uint8_t *a, const uint8_t *b, int w, int h, int gauss) {
    const int ws = gauss ? 11 : 7;
    double k[11][11];
    if (gauss) {
        double g[11], s = 0;
        for (int i = 0; i < 11; i++) { double t = i - 5; g[i] = exp(-t * t / (2 * 1.5 * 1.5)); s += g[i]; }
        for (int i = 0; i < 11; i++) for (int j = 0; j < 11; j++) k[i][j] = (g[i] / s) * (g[j] / s);
    } else {
        for (int i = 0; i < 7; i++) for (int j = 0; j < 7; j++) k[i][j] = 1.0 / 49.0;
    }
    const double cov = gauss ? 1.0 : 49.0 / 48.0, c1 = 0.01 * 0.01, c2 = 0.03 * 0.03;
    double tot = 0; long cnt = 0;
    for (int c = 0; c < 3; c++)
    for (int y0 = 0; y0 + ws <= h; y0++)
    for (int x0 = 0; x0 + ws <= w; x0++) {
        double mx = 0, my = 0, mxx = 0, myy = 0, mxy = 0;
        for (int i = 0; i < ws; i++) for (int j = 0; j < ws; j++) {
            const int p = ((y0 + i) * w + (x0 + j)) * 3 + c;
            const double x = a[p] / 255.0, y = b[p] / 255.0, q = k[i][j];
            mx += q * x; my += q * y; mxx += q * x * x; myy += q * y * y; mxy += q * x * y;
        }
        const double vx = cov * (mxx - mx * mx), vy = cov * (myy - my * my), vxy = cov * (mxy - mx * my);
        tot += ((2 * mx * my + c1) * (2 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2));
        cnt++;
    }
    return tot / cnt;
}
#endif
