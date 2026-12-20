/*
 * tier_gemv_example.c -- standalone verification and failing-twin suite for
 *                        tier_gemv.h.
 *
 *   cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude -o tier_gemv_example \
 *      examples/tier_gemv_example.c && ./tier_gemv_example
 *
 * Tests:
 *   1. Failing twin: near-tie matrix where stopping after 1 tier gives row 0
 *      (1.0078125), while row 1 has 1.0 + 2^-6 = 1.015625; interval guard
 *      detects overlap and resolves row 1 cleanly.
 *   2. Structured 256 x 256 matrices: 100 random queries where coarse tiers
 *      certify top-1 early, matching exact exhaustive 640-bit row dots 100/100
 *      and skipping >50% of multiplications.
 *   3. Exact cancellation + subnormals (bfloat16 2^-133 and f32 2^-149) across
 *      wide octave separation, matching IEEE-754 f64 bits.
 *   4. Exact ties (all tied rows retained, lowest index selected cleanly).
 *   5. Non-finite weight or input rejection (TG_ERR_NONFINITE).
 *   6. Split rows, exact cancellation, count limits and zero products.
 */
#include <stdio.h>
#include <string.h>

#include "tier_gemv.h"
#include "exact_dot_f40.h"

enum { V_EX = 256, D_EX = 256, N_Q = 100 };

static uint64_t rng_s = 0x517CC1B727220A95ULL;
static uint64_t next_u64(void) {
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 7;
    rng_s ^= rng_s << 17;
    return rng_s * 0x2545F4914F6CDD1DULL;
}
static double unit_d(void) {
    return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

static uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static int line(int ok, const char *what) {
    printf("  %s  %s\n", ok ? "ok    " : "BROKEN", what);
    return ok;
}

static size_t exact_argmax_rows(const uint16_t *W, size_t V, size_t d, const uint32_t *xb, tg_i640_t *out_best) {
    size_t best = 0u;
    tg_i640_t bv;
    tg_i640_zero(&bv);
    for (size_t r = 0u; r < V; ++r) {
        tg_i640_t cur;
        tier_gemv_exact_row_bits(W + r * d, xb, d, &cur);
        if (r == 0u || tg_i640_cmp(&cur, &bv) > 0) {
            bv = cur;
            best = r;
        }
    }
    if (out_best) *out_best = bv;
    return best;
}

int main(void) {
    int all = 1;

    /* ---- 1. Failing twin: near-tie resolved via interval guard ---- */
    {
        uint16_t Wt[4] = { 0x3F81u, 0x0000u, 0x3F80u, 0x3C80u }; /* [1.0078125, 0] vs [1.0, 0.015625] */
        uint32_t xt[2] = { 0x3F800000u, 0x3F800000u };           /* [1.0, 1.0] */
        int32_t sx[2];
        uint16_t ex[2], rtmax[2];
        tg_i640_t acc[2];
        size_t rcnt[2];
        uint8_t pruned[2];
        tg_stats_t st;
        tg_status_t rc = tier_gemv_argmax_bits(Wt, 2u, 2u, xt, 1u, sx, ex, acc, rcnt, rtmax, pruned, &st);
        all &= line(rc == TG_OK && st.best_row == 1u && !st.certified_early && st.tiers_evaluated == 2u,
                    "near-tie failing twin: 1-tier naive picks row 0 (1.0078125); certified guard descends to pick row 1 (1.015625)");
    }

    /* ---- 2. Multi-tier certified early exit across 256 x 256 embedding-like rows ---- */
    static uint16_t W[V_EX * D_EX];
    static uint32_t xb[D_EX];
    static int32_t sx[D_EX];
    static uint16_t ex[D_EX], rtmax[V_EX];
    static tg_i640_t acc[V_EX];
    static size_t rcnt[V_EX];
    static uint8_t pruned[V_EX];

    for (size_t r = 0u; r < V_EX; ++r) {
        double scale = (r == 42u) ? 1.5 : 0.25;
        for (size_t j = 0u; j < D_EX; ++j) {
            /* Mix coarse signal columns (first 16) with fine tail columns */
            double mag = (j < 16u) ? scale * (0.5 + 0.5 * unit_d()) : 0.002 * unit_d();
            W[r * D_EX + j] = to_bf16((float)mag);
        }
    }

    size_t agree = 0u, early_cnt = 0u;
    size_t tiers_sum = 0u, total_tiers_sum = 0u;
    uint64_t muls_sum = 0ULL, full_muls_sum = 0ULL;

    for (size_t q = 0u; q < N_Q; ++q) {
        for (size_t j = 0u; j < D_EX; ++j) {
            double v = (j < 16u) ? (1.0 + 0.5 * unit_d()) : 0.01 * unit_d();
            xb[j] = f32_bits((float)v);
        }
        tg_stats_t st;
        if (tier_gemv_argmax_bits(W, V_EX, D_EX, xb, 1u, sx, ex, acc, rcnt, rtmax, pruned, &st) != TG_OK) {
            all = 0;
            break;
        }
        tg_i640_t exact_best;
        size_t truth = exact_argmax_rows(W, V_EX, D_EX, xb, &exact_best);
        if (st.best_row == truth) agree++;
        if (st.certified_early) early_cnt++;
        tiers_sum += st.tiers_evaluated;
        total_tiers_sum += st.total_active_tiers;
        muls_sum += st.muls_performed;
        full_muls_sum += st.muls_full;
    }
    double tier_skip_pct = 100.0 * (1.0 - (double)tiers_sum / (double)total_tiers_sum);
    double mul_skip_pct = 100.0 * (1.0 - (double)muls_sum / (double)full_muls_sum);
    printf("256x256 (%d queries): %zu/%d exact argmax, %zu/%d certified early, %.1f%% tiers skipped, %.1f%% multiplies skipped\n",
           N_Q, agree, N_Q, early_cnt, N_Q, tier_skip_pct, mul_skip_pct);
    all &= line(agree == N_Q, "100/100 certified argmax matches exhaustive 640-bit exact dot across all rows");
    all &= line(early_cnt == N_Q && mul_skip_pct > 50.0, "early exit skips >50% of integer multiplies without losing exact top-1");

    /* ---- 3. Subnormals + catastrophic cancellation parity against exact_dot_f40.h ---- */
    {
        uint16_t Wc[3] = { 0x3F80u, 0xBF80u, 0x0001u }; /* +1.0, -1.0, +2^-133 (BF16 subnormal) */
        uint32_t xc[3] = { 0x3F800000u, 0x3F800000u, 0x3F800000u }; /* [1.0, 1.0, 1.0] */
        tg_i640_t row_acc;
        all &= line(tier_gemv_exact_row_bits(Wc, xc, 3u, &row_acc) == TG_OK, "subnormal cancellation row succeeded");
        uint64_t f64_bits = tg_i640_to_f64_bits(&row_acc);
        double got_d = 0.0;
        memcpy(&got_d, &f64_bits, 8);

        static exact_dot_scratch_t ES;
        exact_f40_t Xf40[3] = {
            exact_f40_from_f32_bits(xc[0]),
            exact_f40_from_f32_bits(xc[1]),
            exact_f40_from_f32_bits(xc[2])
        };
        exact_f40_t ef = exact_dot_bf16_f40(Wc, Xf40, 3u, &ES, NULL);
        uint64_t ef_bits = exact_f40_to_f64_bits(ef);
        all &= line(f64_bits == ef_bits, "catastrophic cancellation + subnormal 2^-133 matches exact_f40_to_f64_bits bit-for-bit");
        (void)got_d;
    }

    /* ---- 4. Exact ties keep lowest winning index ---- */
    {
        uint16_t Wtie[6] = { 0x3F80u, 0x3F00u, 0x4000u, 0x3F80u, 0x4000u, 0x3F80u }; /* [1.5], [3.0], [3.0] */
        uint32_t xtie[2] = { 0x3F800000u, 0x3F800000u };
        tg_stats_t st;
        tg_status_t rc = tier_gemv_argmax_bits(Wtie, 3u, 2u, xtie, 1u, sx, ex, acc, rcnt, rtmax, pruned, &st);
        all &= line(rc == TG_OK && st.best_row == 1u && st.exact_tie && st.tie_count == 2u,
                    "exact ties: selects lowest tied index (row 1 of {1,2}) with tie_count=2");
    }

    /* ---- 5. Non-finite inputs/weights refused ---- */
    {
        uint16_t Winf[2] = { 0x7F80u, 0x3F80u }; /* +Inf */
        uint32_t xok[2] = { 0x3F800000u, 0x3F800000u };
        uint16_t Wok[2] = { 0x3F80u, 0x3F80u };
        uint32_t xnan[2] = { 0x7FC00000u, 0x3F800000u }; /* NaN */
        tg_stats_t st;
        all &= line(tier_gemv_argmax_bits(Winf, 1u, 2u, xok, 1u, sx, ex, acc, rcnt, rtmax, pruned, &st) == TG_ERR_NONFINITE &&
                    tier_gemv_argmax_bits(Wok, 1u, 2u, xnan, 1u, sx, ex, acc, rcnt, rtmax, pruned, &st) == TG_ERR_NONFINITE,
                    "bfloat16 Inf and float32 NaN refused cleanly with TG_ERR_NONFINITE");
    }

    /* Opposite 2^100 tiles leave +2^-31 or -2^-31. Swapping the two
       low exponents leaves both local F40 rounding states unchanged. */
    for (unsigned swap = 0; swap < 2; ++swap) {
        const uint16_t w[] = {0x3f80, 0x3f80, 0xbf80, 0xbf80};
        const uint32_t x[] = {227u<<23, (97u-swap)<<23, 227u<<23, (96u+swap)<<23};
        tg_dot_t a = {0}, b = {0};
        if (tg_dot_append_bits(&a, w, x, 2) != TG_OK ||
            tg_dot_append_bits(&b, w+2, x+2, 2) != TG_OK) return 1;
        tg_dot_t reverse = b;
        if (tg_dot_merge(&reverse, &a) != TG_OK || tg_dot_merge(&a, &b) != TG_OK ||
            reverse.count != 4 || a.count != 4 || tg_i640_cmp(&a.sum, &reverse.sum) != 0)
            return 1;
        if (tg_i640_to_f64_bits(&a.sum) != (((uint64_t)swap << 63) | (UINT64_C(992)<<52)))
            return 1;
    }

    /* ---- 6. Independent chunks, cancellation and the count boundary ---- */
    {
        static uint16_t w[8192];
        static uint32_t x[8192];
        w[0] = 0x7f7fu; w[1536] = 1u; w[8191] = 0xff7fu;
        x[0] = x[8191] = 0x7f7fffffu; x[1536] = 1u;
        tg_dot_t parts[3] = {0};
        int ok = tg_dot_append_bits(&parts[0], w, x, 1536) == TG_OK &&
                 tg_dot_append_bits(&parts[1], w+1536, x+1536, 6655) == TG_OK &&
                 tg_dot_append_bits(&parts[2], w+8191, x+8191, 1) == TG_OK;
        for (unsigned a = 0; a < 3; ++a) {
            for (unsigned b = 0; b < 3; ++b) {
                if (a == b) continue;
                tg_dot_t total = parts[a];
                ok &= tg_dot_merge(&total, &parts[b]) == TG_OK;
                ok &= tg_dot_merge(&total, &parts[3-a-b]) == TG_OK;
                ok &= total.count == 8192 && tg_i640_cmp(&total.sum, &parts[1].sum) == 0;
                ok &= tg_i640_to_f64_bits(&total.sum) == (UINT64_C(741) << 52);
            }
        }
        all &= line(ok, "8192 columns, all six merges of three chunks retain 2^-282 after cancellation");
        static int32_t wide_sx[8192];
        static uint16_t wide_ex[8192];
        tg_stats_t stats;
        int tier_ok = tier_gemv_argmax_bits(w, 1, 8192, x, 1, wide_sx, wide_ex, acc,
                                            rcnt, rtmax, pruned, &stats) == TG_OK &&
                      stats.muls_performed == 3 && stats.tiers_evaluated == 2 &&
                      tg_i640_to_f64_bits(&acc[0]) == (UINT64_C(741) << 52);
        all &= line(tier_ok, "the same sum across a zero at the wide-accumulator boundary");

        tg_dot_t total = {0}, power = {0};
        ok = tg_dot_append_bits(&power, w, x, 1) == TG_OK;
        for (unsigned i = 0; i < 64; ++i) {
            ok &= tg_dot_merge(&total, &power) == TG_OK;
            if (i != 63) ok &= tg_dot_merge(&power, &power) == TG_OK;
        }
        tg_dot_t before = total;
        /* (2^64 - 1) * 255 * (2^24 - 1) * 2^506, in low-to-high limbs. */
        const tg_i640_t expected = {{0,0,0,0,0,0,0, UINT64_C(0xfc00000000000000),
                                     UINT64_C(0x03fffffffc040003), UINT64_C(0x03fbfffc)}};
        ok &= total.count == UINT64_MAX && tg_i640_cmp(&total.sum, &expected) == 0;
        tg_dot_t empty = {0}, zero = {0};
        ok &= tg_dot_append_bits(&zero, w+1, x+1, 1) == TG_OK;
        ok &= zero.count == 1 && tg_i640_cmp(&zero.sum, &empty.sum) == 0;
        ok &= tg_dot_merge(&total, &empty) == TG_OK;
        ok &= tg_dot_merge(&total, &zero) == TG_ERR_COUNT;
        ok &= tg_dot_merge(&total, &parts[2]) == TG_ERR_COUNT;
        ok &= tg_dot_append_bits(&total, w, x, 1) == TG_ERR_COUNT;
        ok &= total.count == before.count && tg_i640_cmp(&before.sum, &total.sum) == 0;
        uint32_t invalid[2] = {0x3f800000u, 0x7fc00000u};
        before = power;
        ok &= tg_dot_append_bits(&power, w, invalid, 2) == TG_ERR_NONFINITE;
        ok &= power.count == before.count && tg_i640_cmp(&before.sum, &power.sum) == 0;
        ok &= tg_dot_append_bits(&power, NULL, NULL, 0) == TG_OK;
        printf("  exact dot state: %zu bytes including count\n", sizeof(tg_dot_t));
        all &= line(ok, "UINT64_MAX terms: empty fits, one zero does not, errors leave state intact");
    }

    printf("%s  all tier_gemv checks hold.\n", all ? "PASS" : "FAIL");
    return all ? 0 : 1;
}
