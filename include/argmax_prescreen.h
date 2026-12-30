/*
 * argmax_prescreen.h -- which rows of a bfloat16 matrix W can still be the
 * argmax of W x, after reading only part of each row: a mean-centred Cauchy-Schwarz
 * prescreen in two stages, then an interval for each row left, every bound
 * rigorous (C99).
 *
 * What it is for. The output-vocabulary projection of a language model is a
 * V x d matrix (for SmolLM2-135M, 49,152 x 576), and greedy decoding needs only
 * the row with the largest score. Most rows can be ruled out after a fraction
 * of the columns: for row v, after the columns S already read,
 *
 *     W_v . x  =  W_v,S . x_S  +  m_R . x_R  +  (W_v,R - m_R) . x_R
 *              <=  p_v  +  c  +  ||W_v,R - m_R|| ||x_R||          (Cauchy-Schwarz)
 *
 * for ANY vector m, R being the columns not yet read. Taking m as the column
 * mean of W makes the last norm small (the rows of an embedding share a large
 * common part), and reading the columns where |x| is largest first makes ||x_R||
 * small. A row whose bound falls below a lower bound of some row's full score
 * cannot be the argmax and is dropped.
 *
 * What makes it rigorous. Every quantity is computed in double precision, and
 * every bound carries the rounding error of the steps that produced it:
 * products of a bfloat16 (8 significant bits) and a float32 (24) are exact in a
 * double. For g = (n + 8) u / (1 - (n + 8) u), the absolute summation
 * error is bounded by g times the sum of magnitudes (u = 2^-53). These are
 * bounded by norms; the square root is computed by Newton's method and rounded
 * up. So the true argmax is never dropped: its true score is at least the lower
 * bound used to prune, and its computed upper bound is at least its true score.
 * A sole survivor wins. Compare multiple survivors before rounding,
 * as in tier_gemv_best_row_bits in tier_gemv.h.
 *
 * The research version this comes from compared floating-point bounds with a
 * fixed slack of 1e-5. That is not a certificate; this is.
 *
 * Limits. Inputs must be finite: a bfloat16 or float32 infinity or NaN is
 * refused. d must be below 2^20 and row indices must fit uint32_t.
 * Use binary32 inputs and round-to-nearest binary64 arithmetic.
 * The header calls nothing from libc or libm.
 *
 * Dependencies: <stddef.h>, <stdint.h> only.
 * License: Apache-2.0
 */
#ifndef ARGMAX_PRESCREEN_H
#define ARGMAX_PRESCREEN_H

/* The bounds charge individual rounding steps. Reassociation can
 * change the steps. These flags are detectable, the runtime rounding
 * mode and every compiler-specific optimization are not. */
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) || \
    (defined(__ASSOCIATIVE_MATH__) && __ASSOCIATIVE_MATH__)
#error "argmax_prescreen.h requires strict IEEE-754 rounding. Disable fast-math and finite-only assumptions."
#endif

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    APRE_OK            = 0,
    APRE_ERR_ARG       = 1,
    APRE_ERR_NONFINITE = 2  /* a bfloat16 or float32 infinity or NaN */
} apre_status_t;

/* What prepare computes once per matrix; the arrays are the caller's. */
typedef struct {
    const uint16_t *W;   /* V x d bfloat16 bit patterns, row-major */
    size_t V, d;
    double *mean;        /* d: column means of W (any vector is valid; the mean makes it tight) */
    double *cnorm2;      /* V: computed ||W_v - mean||^2 */
    double *wnorm;       /* V: computed ||W_v||, rounded up */
    double mnorm;        /* computed ||mean||, rounded up */
} apre_table_t;

/* What one screen did. macs_* count products of a weight and an input. */
typedef struct {
    size_t stage1_survivors, stage2_survivors, stage3_survivors;
    uint64_t macs_screen, macs_full;
} apre_stats_t;

/* A hardware float-to-double conversion may turn an input subnormal
 * into zero before a bound is formed. Even the smallest such value
 * is normal in binary64. Widen its integer fraction directly. */
static inline double apre_widen(uint32_t bits) {
    if ((bits & 0x7f800000u) == 0u) {
        double value = (double)(bits & 0x007fffffu) * 0x1p-149;
        return (bits >> 31) ? -value : value;
    }
    union { uint32_t u; float f; } c;
    c.u = bits;
    return (double)c.f;
}

static inline double apre_bf16(uint16_t b) {
    return apre_widen((uint32_t)b << 16);
}
static inline double apre_abs(double a) { return a < 0.0 ? -a : a; }

/* An upper bound of sqrt(a), a >= 0, without libm: Newton's method from an
 * exponent-halved start. After its first step every Newton iterate is at or
 * above sqrt(a) (the mean of r and a/r is at least their geometric mean), so
 * the result is an upper bound however far it has converged; it is then raised
 * by a relative 2^-48, more than the few units of 2^-53 the rounding of the
 * last steps can take off. */
static inline double apre_sqrt_up(double a) {
    if (!(a > 0.0)) return 0.0;
    union { double d; uint64_t u; } s;
    s.d = a;
    s.u = (s.u >> 1) + 0x1FF8000000000000ULL;          /* within a few percent */
    double r = s.d;
    for (int i = 0; i < 6; ++i) r = 0.5 * (r + a / r);
    return r * (1.0 + 3.552713678800501e-15);          /* 1 + 2^-48 */
}

static inline double apre_gamma(size_t n) {               /* (n + 8) u / (1 - (n + 8) u) */
    double nu = (double)(n + 8u) * 1.1102230246251565e-16;
    return nu / (1.0 - nu);
}

/* Once per matrix: column means, centred and plain row norms. */
static inline apre_status_t apre_prepare(apre_table_t *T, const uint16_t *W, size_t V, size_t d,
                                         double *mean, double *cnorm2, double *wnorm) {
    if (!T || !W || !mean || !cnorm2 || !wnorm || V == 0u || d == 0u ||
        d >= (1u << 20) || V - 1u > UINT32_MAX || V > SIZE_MAX / sizeof(*W) / d)
        return APRE_ERR_ARG;
    for (size_t j = 0u; j < d; ++j) mean[j] = 0.0;
    for (size_t v = 0u; v < V; ++v) {
        const uint16_t *row = W + v * d;
        for (size_t j = 0u; j < d; ++j) {
            if (((row[j] >> 7) & 0xFFu) == 0xFFu) return APRE_ERR_NONFINITE;
            mean[j] += apre_bf16(row[j]);
        }
    }
    double inv = 1.0 / (double)V, m2 = 0.0;
    for (size_t j = 0u; j < d; ++j) { mean[j] *= inv; m2 += mean[j] * mean[j]; }
    for (size_t v = 0u; v < V; ++v) {
        const uint16_t *row = W + v * d;
        double c2 = 0.0, w2 = 0.0;
        for (size_t j = 0u; j < d; ++j) {
            double w = apre_bf16(row[j]), e = w - mean[j];
            c2 += e * e;
            w2 += w * w;
        }
        cnorm2[v] = c2;
        wnorm[v] = apre_sqrt_up(w2 * (1.0 + 2.0 * apre_gamma(d)));
    }
    T->W = W; T->V = V; T->d = d; T->mean = mean; T->cnorm2 = cnorm2; T->wnorm = wnorm;
    T->mnorm = apre_sqrt_up(m2 * (1.0 + 2.0 * apre_gamma(d)));
    return APRE_OK;
}

/* Column order by |x| descending (heap sort; no libc). */
static inline void apre_order(const double *x, size_t d, size_t *ord) {
    for (size_t i = 0u; i < d; ++i) ord[i] = i;
    /* min-heap on |x| sorted in place gives descending order */
    for (size_t start = d / 2u; start-- > 0u;) {
        size_t r = start;
        for (;;) {
            size_t c = 2u * r + 1u;
            if (c >= d) break;
            if (c + 1u < d && apre_abs(x[ord[c + 1u]]) < apre_abs(x[ord[c]])) c++;
            if (apre_abs(x[ord[c]]) < apre_abs(x[ord[r]])) { size_t t = ord[c]; ord[c] = ord[r]; ord[r] = t; r = c; }
            else break;
        }
    }
    for (size_t end = d; end-- > 1u;) {
        size_t t = ord[0]; ord[0] = ord[end]; ord[end] = t;
        size_t r = 0u;
        for (;;) {
            size_t c = 2u * r + 1u;
            if (c >= end) break;
            if (c + 1u < end && apre_abs(x[ord[c + 1u]]) < apre_abs(x[ord[c]])) c++;
            if (apre_abs(x[ord[c]]) < apre_abs(x[ord[r]])) { size_t t2 = ord[c]; ord[c] = ord[r]; ord[r] = t2; r = c; }
            else break;
        }
    }
}

/* A rigorous lower bound of W_v . x, from one full row in double. */
static inline double apre_row_lower(const apre_table_t *T, size_t v, const double *x, double xnorm) {
    const uint16_t *row = T->W + v * T->d;
    double s = 0.0;
    for (size_t j = 0u; j < T->d; ++j) s += apre_bf16(row[j]) * x[j];
    double e = 2.0 * apre_gamma(T->d) * T->wnorm[v] * xnorm;
    return s - e - 4.0 * 1.1102230246251565e-16 * (apre_abs(s) + e);
}

/*
 * Screen one input. x is float32 values (d of them); k1 < k2 < d are the
 * columns read in stages 1 and 2 (by |x|, largest first). Scratch, all the
 * caller's: xd and ord (d each), p and rem (V each). The rows that can still
 * be the argmax are written to cand, *n_cand of them; the true argmax is
 * always among them. Distinct scores can round to the same value.
 * Settle ties by index only after comparing the full sums.
 */
static inline apre_status_t apre_screen(const apre_table_t *T, const float *x, size_t k1, size_t k2,
                                        double *xd, size_t *ord, double *p, double *rem,
                                        uint32_t *cand, size_t *n_cand, apre_stats_t *st) {
    if (!T || !x || !xd || !ord || !p || !rem || !cand || !n_cand) return APRE_ERR_ARG;
    const size_t V = T->V, d = T->d;
    if (!(k1 >= 1u && k1 < k2 && k2 < d)) return APRE_ERR_ARG;
    const double g = apre_gamma(d), u4 = 4.0 * 1.1102230246251565e-16;
    double x2 = 0.0;
    for (size_t j = 0u; j < d; ++j) {
        union { float f; uint32_t u; } c;
        c.f = x[j];
        if (((c.u >> 23) & 0xFFu) == 0xFFu) return APRE_ERR_NONFINITE;
        xd[j] = apre_widen(c.u);
        x2 += xd[j] * xd[j];
    }
    const double xnorm = apre_sqrt_up(x2 * (1.0 + 2.0 * g));
    apre_order(xd, d, ord);

    size_t bounds[3] = { 0u, k1, k2 };
    size_t n = 0u;
    double best_lo = 0.0;
    int have_best = 0;
    uint64_t macs = 0u;
    for (int stage = 0; stage < 2; ++stage) {
        const size_t lo = bounds[stage], hi = bounds[stage + 1];
        /* the common part of the bound over the columns not yet read */
        double c = 0.0, b2 = 0.0;
        for (size_t i = hi; i < d; ++i) { size_t j = ord[i]; c += T->mean[j] * xd[j]; b2 += xd[j] * xd[j]; }
        const double c_err = 2.0 * g * T->mnorm * xnorm;
        const double b2_hi = b2 * (1.0 + 2.0 * g);
        size_t count = (stage == 0) ? V : n;
        /* read the stage's columns for every row still in play */
        size_t arg = 0u;
        double argp = 0.0;
        for (size_t t = 0u; t < count; ++t) {
            size_t v = (stage == 0) ? t : (size_t)cand[t];
            const uint16_t *row = T->W + v * d;
            double pp = (stage == 0) ? 0.0 : p[v], seen = 0.0;
            for (size_t i = lo; i < hi; ++i) {
                size_t j = ord[i];
                double w = apre_bf16(row[j]), e = w - T->mean[j];
                pp += w * xd[j];
                seen += e * e;
            }
            p[v] = pp;
            rem[v] = ((stage == 0) ? T->cnorm2[v] : rem[v]) - seen;
            if (t == 0u || pp > argp) { argp = pp; arg = v; }
        }
        macs += (uint64_t)count * (uint64_t)(hi - lo);
        /* a lower bound from the leading row, read whole */
        double lb = apre_row_lower(T, arg, xd, xnorm);
        macs += d;
        if (!have_best || lb > best_lo) { best_lo = lb; have_best = 1; }
        /* keep every row whose rigorous upper bound reaches it */
        size_t kept = 0u;
        for (size_t t = 0u; t < count; ++t) {
            size_t v = (stage == 0) ? t : (size_t)cand[t];
            double a_hi = (rem[v] > 0.0 ? rem[v] : 0.0) + 3.0 * g * T->cnorm2[v];
            double s = apre_sqrt_up(a_hi * b2_hi);
            double err = 2.0 * g * T->wnorm[v] * xnorm + c_err;
            double ub = p[v] + c + s;
            ub += err + u4 * (apre_abs(p[v]) + apre_abs(c) + s + err);
            if (ub >= best_lo) cand[kept++] = (uint32_t)v;
        }
        n = kept;
        if (st) { if (stage == 0) st->stage1_survivors = n; else st->stage2_survivors = n; }
    }
    /* Stage 3: finish each survivor's score over the columns not yet read, in
     * double, as an interval [s - e, s + e] holding its exact score; keep the
     * rows whose interval reaches the largest lower end. Only these need to be
     * settled exactly. */
    {
        double top_lo = best_lo;
        for (size_t t = 0u; t < n; ++t) {
            size_t v = (size_t)cand[t];
            const uint16_t *row = T->W + v * d;
            double pp = p[v];
            for (size_t i = k2; i < d; ++i) { size_t j = ord[i]; pp += apre_bf16(row[j]) * xd[j]; }
            double e = 2.0 * g * T->wnorm[v] * xnorm;
            e += u4 * (apre_abs(pp) + e);
            p[v] = pp;
            rem[v] = e;                                   /* reused: the half-width */
            if (pp - e > top_lo) top_lo = pp - e;
        }
        macs += (uint64_t)n * (uint64_t)(d - k2);
        size_t kept = 0u;
        for (size_t t = 0u; t < n; ++t) {
            size_t v = (size_t)cand[t];
            if (p[v] + rem[v] >= top_lo) cand[kept++] = (uint32_t)v;
        }
        n = kept;
        if (st) st->stage3_survivors = n;
    }
    *n_cand = n;
    if (st) { st->macs_screen = macs; st->macs_full = (uint64_t)V * (uint64_t)d; }
    return APRE_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* ARGMAX_PRESCREEN_H */
