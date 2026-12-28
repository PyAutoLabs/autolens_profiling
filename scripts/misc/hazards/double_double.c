/* Dense linear algebra with 32 significant digits (each number is an unevaluated sum of two doubles).
 *
 * `exact_evidence.py` compiles and calls this. Matrices are n x n, row by row, with separate arrays for the
 * leading (`h`) and trailing (`l`) parts, and only their lower triangle is read or written.
 */
#include <math.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

typedef double v8 __attribute__((vector_size(64), aligned(8)));
typedef struct { double h, l; } dd;

static inline dd two_sum(double a, double b) {
    double s = a + b, t = s - a;
    return (dd){s, (a - (s - t)) + (b - t)};
}
static inline dd quick(double a, double b) { double s = a + b; return (dd){s, b - (s - a)}; }
static inline dd add(dd a, dd b) {
    dd s = two_sum(a.h, b.h), t = two_sum(a.l, b.l);
    s = quick(s.h, s.l + t.h);
    return quick(s.h, s.l + t.l);
}
static inline dd neg(dd a) { return (dd){-a.h, -a.l}; }
static inline dd mul(dd a, dd b) {
    double p = a.h * b.h;
    return quick(p, fma(a.h, b.h, -p) + (a.h * b.l + a.l * b.h));
}
static inline dd divide(dd a, dd b) {
    double q = a.h / b.h;
    dd r = add(a, neg(mul(b, (dd){q, 0})));
    double q2 = r.h / b.h;
    r = add(r, neg(mul(b, (dd){q2, 0})));
    return add(quick(q, q2), (dd){r.h / b.h, 0});
}
static inline dd root(dd a) {
    double x = sqrt(a.h);
    dd r = add(a, neg(mul((dd){x, 0}, (dd){x, 0})));
    return add((dd){x, 0}, (dd){r.h / (2 * x), 0});
}

static inline v8 load(const double *p) { return *(const v8 *)p; }
static inline v8 product_error(v8 a, v8 b, v8 p) {
#ifdef __AVX512F__
    return (v8)_mm512_fmsub_pd((__m512d)a, (__m512d)b, (__m512d)p);
#else
    v8 e;
    for (int k = 0; k < 8; k++) e[k] = fma(a[k], b[k], -p[k]);
    return e;
#endif
}

/* The sum of a[i] b[i]. Without trailing parts (NULL) the numbers are doubles. The errors of all products and
 * sums are added up separately (Ogita, Rump and Oishi 2005), in two independent sums of eight numbers. */
static dd dot(long n, const double *ah, const double *al, const double *bh, const double *bl) {
    v8 sh[2] = {{0}, {0}}, sl[2] = {{0}, {0}};
    long i = 0;
    for (; i + 16 <= n; i += 16)
        for (int k = 0; k < 2; k++) {
            const long at = i + 8 * k;
            v8 a = load(ah + at), b = load(bh + at), p = a * b, e = product_error(a, b, p);
            if (al) e += a * load(bl + at) + load(al + at) * b;
            v8 s = sh[k] + p, t = s - sh[k];
            sl[k] += ((sh[k] - (s - t)) + (p - t)) + e;
            sh[k] = s;
        }
    dd total = {0, 0};
    for (int k = 0; k < 16; k++) total = add(total, two_sum(sh[k / 8][k % 8], sl[k / 8][k % 8]));
    for (; i < n; i++)
        total = add(total, al ? mul((dd){ah[i], al[i]}, (dd){bh[i], bl[i]})
                              : mul((dd){ah[i], 0}, (dd){bh[i], 0}));
    return total;
}

/* a a^T for the n rows of m doubles in a, in blocks that fit in the cache. */
void gram(long n, long m, const double *a, double *gh, double *gl) {
    const long rows = 64, columns = 1024;
    for (long i = 0; i < n * n; i++) gh[i] = gl[i] = 0;
    for (long c = 0; c < m; c += columns) {
        const long width = m - c < columns ? m - c : columns;
        for (long ib = 0; ib < n; ib += rows)
            for (long jb = 0; jb <= ib; jb += rows)
                for (long i = ib; i < n && i < ib + rows; i++)
                    for (long j = jb; j <= i && j < jb + rows; j++) {
                        dd s = add((dd){gh[i * n + j], gl[i * n + j]},
                                   dot(width, a + i * m + c, 0, a + j * m + c, 0));
                        gh[i * n + j] = s.h;
                        gl[i * n + j] = s.l;
                    }
    }
    for (long i = 0; i < n; i++)
        for (long j = 0; j < i; j++) {
            gh[j * n + i] = gh[i * n + j];
            gl[j * n + i] = gl[i * n + j];
        }
}

/* The Cholesky factor in place. Returns 0, or 1 + the row where the matrix is not positive definite. */
long cholesky(long n, double *h, double *l) {
    for (long i = 0; i < n; i++)
        for (long j = 0; j <= i; j++) {
            dd s = add((dd){h[i * n + j], l[i * n + j]},
                       neg(dot(j, h + i * n, l + i * n, h + j * n, l + j * n)));
            if (i == j) {
                if (!(s.h > 0)) return i + 1;
                s = root(s);
            } else
                s = divide(s, (dd){h[j * n + j], l[j * n + j]});
            h[i * n + j] = s.h;
            l[i * n + j] = s.l;
        }
    return 0;
}

/* Solves L L^T x = b in place, with the factor of `cholesky`. */
void solve(long n, const double *h, const double *l, double *xh, double *xl) {
    for (long i = 0; i < n; i++) {
        dd s = add((dd){xh[i], xl[i]}, neg(dot(i, h + i * n, l + i * n, xh, xl)));
        s = divide(s, (dd){h[i * n + i], l[i * n + i]});
        xh[i] = s.h; xl[i] = s.l;
    }
    for (long i = n - 1; i >= 0; i--) {
        dd x = divide((dd){xh[i], xl[i]}, (dd){h[i * n + i], l[i * n + i]});
        xh[i] = x.h; xl[i] = x.l;
        for (long j = 0; j < i; j++) {
            dd s = add((dd){xh[j], xl[j]}, neg(mul(x, (dd){h[i * n + j], l[i * n + j]})));
            xh[j] = s.h; xl[j] = s.l;
        }
    }
}

/* y = A x for a full n x n matrix. */
void multiply(long n, const double *h, const double *l, const double *xh, const double *xl,
              double *yh, double *yl) {
    for (long i = 0; i < n; i++) {
        dd s = dot(n, h + i * n, l + i * n, xh, xl);
        yh[i] = s.h; yl[i] = s.l;
    }
}
