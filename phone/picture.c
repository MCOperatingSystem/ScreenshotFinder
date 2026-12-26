/* The picture work the search needs a compiler for: joined spots, their boxes,
   filters and hulls. Called from scipy/ (the phone's small stand-in for SciPy). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int32_t top_of(int32_t *up, int32_t i) {
    while (up[i] != i) { up[i] = up[up[i]]; i = up[i]; }
    return i;
}

static void join(int32_t *up, int32_t a, int32_t b) {
    a = top_of(up, a); b = top_of(up, b);
    if (a < b) up[b] = a; else up[a] = b;
}

/* Numbers groups of n things joined by m pairs, in the order of their first member. */
int32_t groups(int32_t n, int64_t m, const int64_t *a, const int64_t *b, int32_t *out) {
    int32_t *up = malloc(sizeof *up * (size_t)(n ? n : 1)), k = 0;
    if (!up) return -1;
    for (int32_t i = 0; i < n; i++) up[i] = i;
    for (int64_t i = 0; i < m; i++) join(up, (int32_t)a[i], (int32_t)b[i]);
    for (int32_t i = 0; i < n; i++) { int32_t t = top_of(up, i); out[i] = t == i ? k++ : out[t]; }
    free(up);
    return k;
}

/* Spots of set pixels touching by a side or a corner: numbered 1, 2, ... in out. */
int32_t spots(int32_t h, int32_t w, const uint8_t *on, int32_t *out) {
    int32_t *up = malloc(sizeof *up * ((size_t)h * w + 1)), k = 0;
    if (!up) return -1;
    for (int32_t y = 0; y < h; y++)
        for (int32_t x = 0; x < w; x++) {
            int32_t i = y * w + x;
            up[i] = i;
            if (!on[i]) continue;
            if (x && on[i - 1]) join(up, i, i - 1);
            if (y) {
                if (on[i - w]) join(up, i, i - w);
                if (x && on[i - w - 1]) join(up, i, i - w - 1);
                if (x + 1 < w && on[i - w + 1]) join(up, i, i - w + 1);
            }
        }
    for (int32_t i = 0; i < h * w; i++) {
        if (!on[i]) { out[i] = 0; continue; }
        int32_t t = top_of(up, i);
        out[i] = t == i ? ++k : out[t];
    }
    free(up);
    return k;
}

/* First and last + 1 row and column of each of n spots. */
void boxes(int32_t h, int32_t w, const int32_t *lab, int32_t n, int32_t *box) {
    for (int32_t k = 0; k < n; k++) { box[4 * k] = h; box[4 * k + 1] = 0; box[4 * k + 2] = w; box[4 * k + 3] = 0; }
    for (int32_t y = 0; y < h; y++)
        for (int32_t x = 0; x < w; x++) {
            int32_t v = lab[y * w + x];
            if (v < 1 || v > n) continue;
            int32_t *b = box + 4 * (v - 1);
            if (y < b[0]) b[0] = y;
            if (y + 1 > b[1]) b[1] = y + 1;
            if (x < b[2]) b[2] = x;
            if (x + 1 > b[3]) b[3] = x + 1;
        }
}

static int32_t mirrored(int32_t i, int32_t n) {   /* d c b a | a b c d | d c b a */
    int32_t p = 2 * n;
    i %= p;
    if (i < 0) i += p;
    return i < n ? i : p - 1 - i;
}

/* Weighted sum of the 2 r + 1 pixels around each one, along rows (axis 1) or columns (axis 0). */
int32_t slide(int32_t h, int32_t w, const double *in, double *out, const double *k, int32_t r, int32_t axis) {
    if (axis == 0) {
        for (int32_t y = 0; y < h; y++) {
            double *o = out + (size_t)y * w;
            memset(o, 0, sizeof *o * w);
            for (int32_t d = -r; d <= r; d++) {
                const double *s = in + (size_t)mirrored(y + d, h) * w;
                const double c = k[d + r];
                for (int32_t x = 0; x < w; x++) o[x] += c * s[x];
            }
        }
        return 0;
    }
    double *line = malloc(sizeof *line * ((size_t)w + 2 * r + 1));
    if (!line) return -1;
    for (int32_t y = 0; y < h; y++) {
        const double *s = in + (size_t)y * w;
        double *o = out + (size_t)y * w;
        for (int32_t x = -r; x < w + r; x++) line[x + r] = x < 0 || x >= w ? s[mirrored(x, w)] : s[x];
        memset(o, 0, sizeof *o * w);
        for (int32_t d = 0; d <= 2 * r; d++) {
            const double c = k[d];
            for (int32_t x = 0; x < w; x++) o[x] += c * line[x + d];
        }
    }
    free(line);
    return 0;
}

static const double *P;
static int by_place(const void *a, const void *b) {
    const double *p = P + 2 * *(const int32_t *)a, *q = P + 2 * *(const int32_t *)b;
    if (p[0] != q[0]) return p[0] < q[0] ? -1 : 1;
    return p[1] < q[1] ? -1 : p[1] > q[1];
}

static double turn(int32_t a, int32_t b, int32_t c) {
    return (P[2 * b] - P[2 * a]) * (P[2 * c + 1] - P[2 * a + 1]) - (P[2 * b + 1] - P[2 * a + 1]) * (P[2 * c] - P[2 * a]);
}

/* Corners of the smallest convex shape around n points, counter-clockwise; under 3 if they are on one line.
   (One search runs at a time, so the shared pointer is fine.) */
int32_t hull(int32_t n, const double *pts, int32_t *out) {
    int32_t *o = malloc(sizeof *o * (size_t)(n ? n : 1)), k = 0;
    if (!o) return -1;
    P = pts;
    for (int32_t i = 0; i < n; i++) o[i] = i;
    qsort(o, n, sizeof *o, by_place);
    for (int32_t i = 0; i < n; i++) {
        while (k >= 2 && turn(out[k - 2], out[k - 1], o[i]) <= 1e-12) k--;
        out[k++] = o[i];
    }
    for (int32_t i = n - 2, low = k + 1; i >= 0; i--) {
        while (k >= low && turn(out[k - 2], out[k - 1], o[i]) <= 1e-12) k--;
        out[k++] = o[i];
    }
    free(o);
    return k - 1;
}
