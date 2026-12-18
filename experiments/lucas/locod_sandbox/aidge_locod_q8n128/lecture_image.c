/* Lecture d'image 64x64 (PNG 8 bits, PPM P6 ou .bin float32 CHW), reprise de aidge_locod/aidge_core.c */
/* ---------- Decodeur PNG minimal (aucune bibliotheque) ----------
   PNG 8 bits non entrelace : gris, gris+alpha, RGB, RGBA ou palette ; l'alpha est ignore.
   Decompression "inflate" (RFC 1951) sur le modele de puff.c (Mark Adler), puis filtres PNG. */
typedef struct { const unsigned char *in; size_t inlen, inpos; unsigned bitbuf, bitcnt;
                 unsigned char *out; size_t outlen, outpos; } inflate_t;
typedef struct { short count[16]; short symbol[288]; } huffman_t;

static int inf_bits(inflate_t *s, int need) {
    unsigned val = s->bitbuf;
    while (s->bitcnt < (unsigned)need) {
        if (s->inpos >= s->inlen) return -1;                      /* donnees tronquees */
        val |= (unsigned)s->in[s->inpos++] << s->bitcnt;
        s->bitcnt += 8;
    }
    s->bitbuf = val >> need;
    s->bitcnt -= need;
    return (int)(val & ((1u << need) - 1));
}
static int inf_construct(huffman_t *h, const short *length, int n) {
    short offs[16]; int len, sym;
    for (len = 0; len < 16; len++) h->count[len] = 0;
    for (sym = 0; sym < n; sym++) h->count[length[sym]]++;
    offs[1] = 0;
    for (len = 1; len < 15; len++) offs[len + 1] = offs[len] + h->count[len];
    for (sym = 0; sym < n; sym++) if (length[sym] != 0) h->symbol[offs[length[sym]]++] = sym;
    return 0;
}
static int inf_decode(inflate_t *s, const huffman_t *h) {
    int len, code = 0, first = 0, index = 0, b;
    for (len = 1; len < 16; len++) {
        if ((b = inf_bits(s, 1)) < 0) return -1;
        code |= b;
        if (code - h->count[len] < first) return h->symbol[index + (code - first)];
        index += h->count[len]; first += h->count[len];
        first <<= 1; code <<= 1;
    }
    return -1;
}
static int inf_codes(inflate_t *s, const huffman_t *lencode, const huffman_t *distcode) {
    static const short lbase[29] = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
    static const short lext[29] = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
    static const short dbase[30] = {1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
    static const short dext[30] = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
    int sym, len, e; size_t dist;
    for (;;) {
        if ((sym = inf_decode(s, lencode)) < 0) return -1;
        if (sym < 256) {                                          /* octet litteral */
            if (s->outpos >= s->outlen) return -1;
            s->out[s->outpos++] = (unsigned char)sym;
        } else if (sym == 256) {                                  /* fin du bloc */
            return 0;
        } else {                                                  /* copie (longueur, distance) */
            sym -= 257;
            if (sym >= 29 || (e = inf_bits(s, lext[sym])) < 0) return -1;
            len = lbase[sym] + e;
            if ((sym = inf_decode(s, distcode)) < 0 || sym >= 30 || (e = inf_bits(s, dext[sym])) < 0) return -1;
            dist = (size_t)(dbase[sym] + e);
            if (dist > s->outpos || s->outpos + len > s->outlen) return -1;
            while (len--) { s->out[s->outpos] = s->out[s->outpos - dist]; s->outpos++; }
        }
    }
}
static int inf_stored(inflate_t *s) {
    unsigned len;
    s->bitbuf = 0; s->bitcnt = 0;                                 /* aligner sur un octet */
    if (s->inpos + 4 > s->inlen) return -1;
    len = s->in[s->inpos] | (s->in[s->inpos + 1] << 8);
    if ((s->in[s->inpos + 2] | (s->in[s->inpos + 3] << 8)) != (~len & 0xffff)) return -1;
    s->inpos += 4;
    if (s->inpos + len > s->inlen || s->outpos + len > s->outlen) return -1;
    memcpy(s->out + s->outpos, s->in + s->inpos, len);
    s->inpos += len; s->outpos += len;
    return 0;
}
static int inf_fixed(inflate_t *s) {
    static huffman_t lencode, distcode; static int pret = 0;
    if (!pret) {
        short lengths[288]; int sym;
        for (sym = 0; sym < 144; sym++) lengths[sym] = 8;
        for (; sym < 256; sym++) lengths[sym] = 9;
        for (; sym < 280; sym++) lengths[sym] = 7;
        for (; sym < 288; sym++) lengths[sym] = 8;
        inf_construct(&lencode, lengths, 288);
        for (sym = 0; sym < 30; sym++) lengths[sym] = 5;
        inf_construct(&distcode, lengths, 30);
        pret = 1;
    }
    return inf_codes(s, &lencode, &distcode);
}
static int inf_dynamic(inflate_t *s) {
    static const short order[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
    short lengths[320]; huffman_t lencode, distcode;
    int nlen, ndist, ncode, index, sym, len, rep;
    if ((nlen = inf_bits(s, 5)) < 0 || (ndist = inf_bits(s, 5)) < 0 || (ncode = inf_bits(s, 4)) < 0) return -1;
    nlen += 257; ndist += 1; ncode += 4;
    if (nlen > 286 || ndist > 30) return -1;
    for (index = 0; index < ncode; index++) { if ((len = inf_bits(s, 3)) < 0) return -1; lengths[order[index]] = len; }
    for (; index < 19; index++) lengths[order[index]] = 0;
    inf_construct(&lencode, lengths, 19);
    for (index = 0; index < nlen + ndist; ) {
        if ((sym = inf_decode(s, &lencode)) < 0) return -1;
        if (sym < 16) { lengths[index++] = sym; continue; }
        len = 0;
        if (sym == 16) { if (index == 0 || (rep = inf_bits(s, 2)) < 0) return -1; len = lengths[index - 1]; rep += 3; }
        else if (sym == 17) { if ((rep = inf_bits(s, 3)) < 0) return -1; rep += 3; }
        else { if ((rep = inf_bits(s, 7)) < 0) return -1; rep += 11; }
        if (index + rep > nlen + ndist) return -1;
        while (rep--) lengths[index++] = len;
    }
    inf_construct(&lencode, lengths, nlen);
    inf_construct(&distcode, lengths + nlen, ndist);
    return inf_codes(s, &lencode, &distcode);
}
static int inflate_zlib(const unsigned char *in, size_t inlen, unsigned char *out, size_t outlen) {
    inflate_t s; int last, type, err;
    if (inlen < 2 || (in[0] & 0x0f) != 8 || ((in[0] << 8) | in[1]) % 31 != 0) return -1;   /* en-tete zlib */
    s.in = in; s.inlen = inlen; s.inpos = 2; s.bitbuf = 0; s.bitcnt = 0;
    s.out = out; s.outlen = outlen; s.outpos = 0;
    do {
        if ((last = inf_bits(&s, 1)) < 0 || (type = inf_bits(&s, 2)) < 0) return -1;
        err = type == 0 ? inf_stored(&s) : type == 1 ? inf_fixed(&s) : type == 2 ? inf_dynamic(&s) : -1;
        if (err) return -1;
    } while (!last);
    return s.outpos == outlen ? 0 : -1;
}
static unsigned lire_be32(const unsigned char *p) { return ((unsigned)p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]; }

/* PNG 64x64 -> rgb[64*64*3] ; renvoie 0 si tout va bien */
static int lire_png(const char *nom, unsigned char *rgb) {
    static const unsigned char signature[8] = {137, 'P', 'N', 'G', 13, 10, 26, 10};
    static const int canaux_par_type[7] = {1, 0, 3, 1, 2, 0, 4};
    static unsigned char brut[64 * (1 + 64 * 4)];                 /* lignes filtrees, au plus RGBA */
    unsigned char palette[256 * 3], *fichier = NULL, *idat = NULL;
    size_t taille, pos = 8, nidat = 0;
    int w = 0, h = 0, prof = 0, type = -1, entrelace = 0, ok = -1;
    FILE *f = fopen(nom, "rb");
    if (!f) { printf("impossible d'ouvrir %s\n", nom); return -1; }
    fseek(f, 0, SEEK_END); taille = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    fichier = malloc(taille); idat = malloc(taille);
    if (!fichier || !idat || fread(fichier, 1, taille, f) != taille) { printf("%s : lecture impossible\n", nom); goto fin; }
    if (taille < 8 || memcmp(fichier, signature, 8) != 0) { printf("%s n'est pas un PNG\n", nom); goto fin; }
    while (pos + 12 <= taille) {                                  /* parcours des blocs (chunks) */
        unsigned n = lire_be32(fichier + pos);
        const unsigned char *t = fichier + pos + 4, *d = fichier + pos + 8;
        if (pos + 12 + n > taille) break;
        if (!memcmp(t, "IHDR", 4)) { w = lire_be32(d); h = lire_be32(d + 4); prof = d[8]; type = d[9]; entrelace = d[12]; }
        else if (!memcmp(t, "PLTE", 4)) memcpy(palette, d, n < sizeof(palette) ? n : sizeof(palette));
        else if (!memcmp(t, "IDAT", 4)) { memcpy(idat + nidat, d, n); nidat += n; }
        else if (!memcmp(t, "IEND", 4)) break;
        pos += 12 + n;
    }
    if (w != 64 || h != 64) { printf("%s : %dx%d, il faut une image 64x64\n", nom, w, h); goto fin; }
    if (prof != 8 || entrelace || type < 0 || type > 6 || canaux_par_type[type] == 0) {
        printf("%s : PNG non pris en charge (profondeur %d, type %d, entrelace %d) : il faut 8 bits, non entrelace\n",
               nom, prof, type, entrelace);
        goto fin;
    }
    {
        int bpp = canaux_par_type[type], ligne = 64 * bpp, y, x, k;
        size_t attendu = (size_t)64 * (1 + ligne);
        if (inflate_zlib(idat, nidat, brut, attendu) != 0) { printf("%s : donnees PNG corrompues\n", nom); goto fin; }
        for (y = 0; y < 64; y++) {                                /* filtres PNG, ligne par ligne */
            unsigned char *cur = brut + y * (1 + ligne) + 1, *prec = y ? cur - (1 + ligne) : NULL;
            int filtre = cur[-1];
            for (x = 0; x < ligne; x++) {
                int a = x >= bpp ? cur[x - bpp] : 0, b = prec ? prec[x] : 0, c = (prec && x >= bpp) ? prec[x - bpp] : 0;
                int p, pa, pb, pc, v;
                switch (filtre) {
                case 0: v = 0; break;
                case 1: v = a; break;
                case 2: v = b; break;
                case 3: v = (a + b) / 2; break;
                case 4: p = a + b - c; pa = abs(p - a); pb = abs(p - b); pc = abs(p - c);
                        v = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c); break;
                default: printf("%s : filtre PNG inconnu (%d)\n", nom, filtre); goto fin;
                }
                cur[x] = (unsigned char)(cur[x] + v);
            }
            for (x = 0; x < 64; x++) {                            /* conversion en RGB (alpha ignore) */
                unsigned char *px = cur + x * bpp, *o = rgb + (y * 64 + x) * 3;
                if (type == 3) for (k = 0; k < 3; k++) o[k] = palette[px[0] * 3 + k];
                else if (type == 0 || type == 4) o[0] = o[1] = o[2] = px[0];
                else for (k = 0; k < 3; k++) o[k] = px[k];
            }
        }
    }
    ok = 0;
fin:
    fclose(f); free(fichier); free(idat);
    return ok;
}

static int finit_par(const char *nom, const char *ext) {      /* comparaison sans tenir compte des majuscules */
    size_t n = strlen(nom), e = strlen(ext), i;
    if (n < e) return 0;
    for (i = 0; i < e; i++) if (tolower((unsigned char)nom[n - e + i]) != ext[i]) return 0;
    return 1;
}

/* Lecture de l'image : PNG ou PPM (P6) 64x64, valeurs / 255 ; ou .bin de 3*64*64 float32 (C,H,W) */
static int lire_image(const char *nom, float *chw) {
    FILE *f;
    size_t len = strlen(nom);
    int w, h, maxv, c, p, ch;
    static unsigned char rgb[64 * 64 * 3];
    if (finit_par(nom, ".png")) {
        if (lire_png(nom, rgb) != 0) return -1;
        for (c = 0; c < 3; c++)
            for (p = 0; p < 64 * 64; p++) chw[c * 64 * 64 + p] = rgb[p * 3 + c] / 255.0f;
        return 0;
    }
    f = fopen(nom, "rb");
    if (!f) { printf("impossible d'ouvrir %s\n", nom); return -1; }
    if (len > 4 && strcmp(nom + len - 4, ".bin") == 0) {
        int ok = fread(chw, sizeof(float), 3 * 64 * 64, f) == 3 * 64 * 64;
        fclose(f);
        if (!ok) printf("%s : il faut 3*64*64 float32\n", nom);
        return ok ? 0 : -1;
    }
    if (fgetc(f) != 'P' || fgetc(f) != '6') { printf("%s n'est pas un PPM binaire (P6)\n", nom); fclose(f); return -1; }
    for (c = 0; c < 3; c++) {                       /* largeur, hauteur, valeur max (commentaires # ignores) */
        int *dst = c == 0 ? &w : c == 1 ? &h : &maxv;
        while ((ch = fgetc(f)) == '#' || ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t')
            if (ch == '#') while ((ch = fgetc(f)) != '\n' && ch != EOF) ;
        ungetc(ch, f);
        if (fscanf(f, "%d", dst) != 1) { printf("en-tete PPM illisible\n"); fclose(f); return -1; }
    }
    fgetc(f);
    if (w != 64 || h != 64 || maxv != 255) { printf("%s : %dx%d (max %d), il faut 64x64 (max 255)\n", nom, w, h, maxv); fclose(f); return -1; }
    if (fread(rgb, 1, sizeof(rgb), f) != sizeof(rgb)) { printf("%s : donnees incompletes\n", nom); fclose(f); return -1; }
    fclose(f);
    for (c = 0; c < 3; c++)
        for (p = 0; p < 64 * 64; p++) chw[c * 64 * 64 + p] = rgb[p * 3 + c] / 255.0f;
    return 0;
}

