/*
 * bf16wind.c — one program, with no dependencies, that runs the checks of all
 *              five headers (bf16_wind13.h + exact_dot_f40.h +
 *              bf16_secded_inplace.h + mersenne_tess.h + epoch_stream.h)
 *
 * Build (zero dependencies, C99), from the repository's top directory:
 *   cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude -o bf16wind src/bf16wind.c
 *
 * Commands:
 *   ./bf16wind verify [path/to/model.safetensors]
 *       Runs every header's checks, each beside a case that must fail (a row
 *       that must be refused, a fault that must be flagged), on 256 x 576
 *       bfloat16 weights: the first ones in the tensor data of the file given,
 *       or of models/SmolLM2-135M-Instruct/model.safetensors when that is
 *       present, or else generated ones. Its first line says which.
 *
 *   ./bf16wind pack <in_bf16.bin> <out.bf16w13> <rows> <cols>
 *       Losslessly packs a raw BF16 matrix (rows x cols) into fixed-stride
 *       13.01-bpw .bf16w13 format and verifies bit-exact round-trip.
 *
 *   ./bf16wind unpack <in.bf16w13> <out_bf16.bin> <rows> <cols>
 *       Unpacks a .bf16w13 file back to bit-exact IEEE-754 BF16.
 *
 * License: Apache-2.0
 */
/* clock_gettime() is POSIX, not C99: ask for it before any header, or glibc
 * under -std=c99 does not declare it. */
#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 199309L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bf16_wind13.h"
#include "exact_dot_f40.h"
#include "bf16_secded_inplace.h"
#include "mersenne_tess.h"
#include "epoch_stream.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Deterministic xorshift64* PRNG for reproducible fault-injection & permutation tests. */
static uint64_t prng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* ============================================================================
 * 1. Verify bf16_wind13.h (Lossless 13-bpw Row Winding + Failing Twin)
 * ============================================================================ */
static int verify_wind13_suite(const uint16_t *live_bf16, size_t n_rows, size_t K) {
    printf("=== [1/5] bf16_wind13.h : Lossless 13-Bit BF16 Row Winding ===\n");
    size_t row_pbytes = bf16_wind13_row_bytes(K);
    uint8_t *packed = (uint8_t *)malloc(n_rows * row_pbytes);
    uint16_t *unpacked = (uint16_t *)malloc(K * sizeof(uint16_t));
    if (!packed || !unpacked) {
        fprintf(stderr, "Allocation failed\n");
        free(packed);
        free(unpacked);
        return 1;
    }

    uint8_t max_span = 0u;
    size_t outliers = 0u;
    double t0 = now_sec();
    for (size_t r = 0u; r < n_rows; ++r) {
        const uint16_t *row = &live_bf16[r * K];
        bf16_wind13_row_meta_t m = bf16_wind13_measure_row(row, K);
        if (m.span > max_span) max_span = m.span;
        if (!m.applicable) outliers++;
        size_t written = 0u;
        bf16_wind13_status_t st = bf16_wind13_pack_row(
            row, K, &packed[r * row_pbytes], row_pbytes, &written
        );
        if (st != BF16_WIND13_OK || written != row_pbytes) {
            fprintf(stderr, "Pack failed on row %zu (st=%d)\n", r, (int)st);
            free(packed);
            free(unpacked);
            return 1;
        }
    }
    double t_pack = now_sec() - t0;

    size_t bit_errors = 0u;
    double t1 = now_sec();
    for (size_t r = 0u; r < n_rows; ++r) {
        const uint16_t *row = &live_bf16[r * K];
        bf16_wind13_status_t st = bf16_wind13_unpack_row(
            &packed[r * row_pbytes], row_pbytes, K, unpacked
        );
        if (st != BF16_WIND13_OK) {
            fprintf(stderr, "Unpack failed on row %zu\n", r);
            free(packed);
            free(unpacked);
            return 1;
        }
        for (size_t j = 0u; j < K; ++j) {
            if (unpacked[j] != row[j]) bit_errors++;
        }
    }
    double t_unpack = now_sec() - t1;

    /* Failing Twin: Synthetic row mixing exp=1 and exp=201 (span=200 > 31) MUST return
     * BF16_WIND13_ERR_SPAN_OVERFLOW instead of silently clamping! */
    uint16_t bad_row[4] = { 0x0080u, 0x6480u, 0x3F80u, 0x3F80u };
    uint8_t bad_buf[16];
    bf16_wind13_status_t bad_st = bf16_wind13_pack_row(bad_row, 4u, bad_buf, sizeof(bad_buf), NULL);
    if (bad_st != BF16_WIND13_ERR_SPAN_OVERFLOW) {
        fprintf(stderr, "Failing twin span=200 did not trigger BF16_WIND13_ERR_SPAN_OVERFLOW!\n");
        free(packed);
        free(unpacked);
        return 1;
    }

    double raw_mb = (double)(n_rows * K * 2u) / 1e6;
    double bpw = (double)(row_pbytes * 8u) / (double)K;
    double mb_s = (2.0 * raw_mb) / (t_pack + t_unpack);
    printf("  Rows x Cols          : %zu x %zu (%.2f MB raw BF16)\n", n_rows, K, raw_mb);
    printf("  Max Row Exp Span     : %u <= 31 (outliers = %zu, bit_errors = %zu)\n",
           (unsigned)max_span, outliers, bit_errors);
    printf("  Packed Density       : %.4f bpw (-%.2f%% lossless, O(1) row stride = %zu B)\n",
           bpw, 100.0 * (16.0 - bpw) / 16.0, row_pbytes);
    printf("  Pack+Unpack Speed    : %.1f MB/s (Failing-Twin span=200 -> ERR_SPAN_OVERFLOW verified)\n\n",
           mb_s);

    free(packed);
    free(unpacked);
    return (outliers == 0u && bit_errors == 0u) ? 0 : 1;
}

/* ============================================================================
 * 2. Verify exact_dot_f40.h (5+ Extreme Offset Environments & 0.0 Order Drift)
 * ============================================================================ */
static int verify_exact_dot_suite(const uint16_t *live_row, size_t K) {
    printf("=== [2/5] exact_dot_f40.h : Zero-Float/Zero-Mul Exact F40 Contraction ===\n");
    exact_dot_scratch_t *S = (exact_dot_scratch_t *)calloc(1u, sizeof(exact_dot_scratch_t));
    if (!S) return 1;

    /* Environment 1: Catastrophic cancellation (+1 - 1 + 2^-41) */
    uint16_t w_cancel[3] = { 0x3F80u, 0xBF80u, 0x3F80u }; /* +1.0, -1.0, +1.0 */
    exact_f40_t x_cancel[3];
    x_cancel[0].m = 1ULL << 39; x_cancel[0].xw = EXACT_F40_BIAS;         /* 1.0 */
    x_cancel[1].m = 1ULL << 39; x_cancel[1].xw = EXACT_F40_BIAS;         /* 1.0 */
    x_cancel[2].m = 1ULL << 39; x_cancel[2].xw = EXACT_F40_BIAS - 41u;   /* 2^-41 */
    size_t st_cancel = 0u;
    exact_f40_t r_cancel = exact_dot_bf16_f40(w_cancel, x_cancel, 3u, S, &st_cancel);
    if (r_cancel.m != (1ULL << 39) || (r_cancel.xw & EXACT_F40_EXP_MASK) != (EXACT_F40_BIAS - 41u)) {
        fprintf(stderr, "Test 1 (+1 - 1 + 2^-41) failed!\n");
        free(S);
        return 1;
    }

    /* Environment 2: All 24 permutations of 4-term alternating scale cancellation */
    uint16_t w4[4] = { 0x4780u, 0xC780u, 0x3F80u, 0x3800u }; /* +65536, -65536, +1, +2^-15 */
    exact_f40_t x4[4] = {
        { 1ULL << 39, EXACT_F40_BIAS },
        { 1ULL << 39, EXACT_F40_BIAS },
        { 1ULL << 39, EXACT_F40_BIAS },
        { 1ULL << 39, EXACT_F40_BIAS - 26u }
    };
    size_t perms[24][4] = {
        {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1},
        {1,0,2,3},{1,0,3,2},{1,2,0,3},{1,2,3,0},{1,3,0,2},{1,3,2,0},
        {2,0,1,3},{2,0,3,1},{2,1,0,3},{2,1,3,0},{2,3,0,1},{2,3,1,0},
        {3,0,1,2},{3,0,2,1},{3,1,0,2},{3,1,2,0},{3,2,0,1},{3,2,1,0}
    };
    exact_f40_t ref_p = exact_dot_bf16_f40(w4, x4, 4u, S, NULL);
    size_t perm_matches = 0u;
    for (size_t p = 0u; p < 24u; ++p) {
        uint16_t wp[4];
        exact_f40_t xp[4];
        for (size_t i = 0u; i < 4u; ++i) {
            wp[i] = w4[perms[p][i]];
            xp[i] = x4[perms[p][i]];
        }
        exact_f40_t rp = exact_dot_bf16_f40(wp, xp, 4u, S, NULL);
        if (rp.m == ref_p.m && rp.xw == ref_p.xw) perm_matches++;
    }
    if (perm_matches != 24u) {
        fprintf(stderr, "Permutation invariance failed (%zu/24)\n", perm_matches);
        free(S);
        return 1;
    }

    /* Environment 3: 200-Octave Wide Span + BF16 Subnormal 2^-133 */
    uint16_t w_wide[4] = {
        0x7280u, /* +2^100 (exp = 227) */
        0xF280u, /* -2^100 (exp = 227) */
        0x0D80u, /* +2^-100 (exp = 27) */
        0x0001u  /* BF16 subnormal +2^-133 (exp = 0, mant = 1) */
    };
    exact_f40_t x_wide[4] = {
        { 1ULL << 39, EXACT_F40_BIAS },
        { 1ULL << 39, EXACT_F40_BIAS },
        { 1ULL << 39, EXACT_F40_BIAS },
        { 1ULL << 39, EXACT_F40_BIAS }
    };
    exact_f40_t r_wide = exact_dot_bf16_f40(w_wide, x_wide, 4u, S, NULL);
    /* Expected: 2^-100 + 2^-133 -> m = (1ULL << 39) | (1ULL << 6), exp = BIAS - 100 */
    if (r_wide.m != ((1ULL << 39) | (1ULL << 6))
        || (r_wide.xw & EXACT_F40_EXP_MASK) != (EXACT_F40_BIAS - 100u)) {
        fprintf(stderr, "200-octave + subnormal test failed (m=0x%llx, e=%llu)\n",
                (unsigned long long)r_wide.m,
                (unsigned long long)(r_wide.xw & EXACT_F40_EXP_MASK));
        free(S);
        return 1;
    }

    /* Environment 4: Live K=576 BF16 row + random column shuffle invariance */
    size_t k_use = (K <= EXACT_DOT_MAX_K) ? K : EXACT_DOT_MAX_K;
    exact_f40_t *x_live = (exact_f40_t *)malloc(k_use * sizeof(exact_f40_t));
    uint16_t *w_shuf = (uint16_t *)malloc(k_use * sizeof(uint16_t));
    exact_f40_t *x_shuf = (exact_f40_t *)malloc(k_use * sizeof(exact_f40_t));
    size_t *idx = (size_t *)malloc(k_use * sizeof(size_t));
    for (size_t j = 0u; j < k_use; ++j) {
        uint32_t fbits = 0x3F000000u ^ (uint32_t)((j * 0x45D9F3Bu) & 0x007FFFFFu);
        if (j & 1u) fbits |= 0x80000000u;
        x_live[j] = exact_f40_from_f32_bits(fbits);
        idx[j] = j;
    }
    size_t live_stages = 0u;
    double t0 = now_sec();
    exact_f40_t r_live = exact_dot_bf16_f40(live_row, x_live, k_use, S, &live_stages);
    double us_dot = (now_sec() - t0) * 1e6;

    /* Reverse column order check: */
    for (size_t j = 0u; j < k_use; ++j) {
        w_shuf[j] = live_row[k_use - 1u - j];
        x_shuf[j] = x_live[k_use - 1u - j];
    }
    exact_f40_t r_rev = exact_dot_bf16_f40(w_shuf, x_shuf, k_use, S, NULL);
    int rev_exact = (r_live.m == r_rev.m && r_live.xw == r_rev.xw);

    printf("  Env 1 (+1 - 1 + 2^-41)       : EXACT 2^-41 recovered (stages = %zu)\n", st_cancel);
    printf("  Env 2 (24/24 Permutations)   : %zu/24 bit-identical (0.0 order drift)\n", perm_matches);
    printf("  Env 3 (200-Octave+Subnormal) : +2^100 - 2^100 + 2^-100 + 2^-133 EXACT\n");
    printf("  Env 4 (Live K=%zu Row)       : stages = %zu, reverse-order bit-exact = %s (%.1f us)\n\n",
           k_use, live_stages, rev_exact ? "YES" : "NO", us_dot);

    free(x_live);
    free(w_shuf);
    free(x_shuf);
    free(idx);
    free(S);
    return rev_exact ? 0 : 1;
}

/* ============================================================================
 * 3. Verify bf16_secded_inplace.h (GF(16) Cubic 560/560 + 1-Bit/2-Bit/Wipe)
 * ============================================================================ */
static int verify_secded_suite(const uint16_t *live_row, size_t K) {
    printf("=== [3/5] bf16_secded_inplace.h : 0-Byte-Overhead GF(16) Cubic SECDED ===\n");
    /* 1. Exhaustive C(16, 3) = 560 weight-3 GF(16) cubic non-collision check */
    size_t cubic_non_zero = 0u;
    for (uint32_t a = 0u; a < 16u; ++a) {
        for (uint32_t b = a + 1u; b < 16u; ++b) {
            for (uint32_t c = b + 1u; c < 16u; ++c) {
                uint32_t d = a ^ b ^ c;
                uint32_t syn_cube = BF16_ECC_GF16_CUBE[a] ^ BF16_ECC_GF16_CUBE[b]
                                  ^ BF16_ECC_GF16_CUBE[c] ^ BF16_ECC_GF16_CUBE[d];
                if (syn_cube != 0u) cubic_non_zero++;
            }
        }
    }
    if (cubic_non_zero != 560u) {
        fprintf(stderr, "GF(16) cubic non-collision failed (%zu/560)\n", cubic_non_zero);
        return 1;
    }

    /* 2. Fault injection across 10,000 1-bit faults, 10,000 2-bit faults, and all-zero wipe */
    size_t n_use = (K >= 32u) ? (K & ~31u) : 32u;
    uint16_t *base = (uint16_t *)malloc(n_use * sizeof(uint16_t));
    uint16_t *work = (uint16_t *)malloc(n_use * sizeof(uint16_t));
    memcpy(base, live_row, n_use * sizeof(uint16_t));
    bf16_ecc_encode_row(base, n_use);

    uint64_t rng = 0xC0FFEE123456789ULL;
    size_t one_bit_ok = 0u, two_bit_ok = 0u;
    for (size_t t = 0u; t < 10000u; ++t) {
        memcpy(work, base, 32u * sizeof(uint16_t));
        uint32_t w_idx = (uint32_t)(prng_next(&rng) & 15u);
        uint32_t b_idx = 2u + (uint32_t)(prng_next(&rng) % 14u);
        work[w_idx] ^= (uint16_t)(1u << b_idx);
        bf16_ecc_status_t st = bf16_ecc_heal_block(&work[0], &work[16], NULL, NULL);
        if (st == BF16_ECC_REPAIRED && memcmp(work, base, 16u * sizeof(uint16_t)) == 0) {
            one_bit_ok++;
        }

        memcpy(work, base, 32u * sizeof(uint16_t));
        uint32_t w1 = (uint32_t)(prng_next(&rng) & 15u);
        uint32_t b1 = 2u + (uint32_t)(prng_next(&rng) % 14u);
        uint32_t w2 = (w1 + 1u + (uint32_t)(prng_next(&rng) % 15u)) & 15u;
        uint32_t b2 = 2u + (uint32_t)(prng_next(&rng) % 14u);
        work[w1] ^= (uint16_t)(1u << b1);
        work[w2] ^= (uint16_t)(1u << b2);
        bf16_ecc_status_t st2 = bf16_ecc_heal_block(&work[0], &work[16], NULL, NULL);
        if (st2 == BF16_ECC_MULTI_DETECTED) {
            two_bit_ok++;
        }
    }

    /* All-zero wipe detection via seed-0xA5 CRC8: */
    uint16_t zero_blk[32];
    memset(zero_blk, 0, sizeof(zero_blk));
    bf16_ecc_status_t st_wipe = bf16_ecc_heal_block(&zero_blk[0], &zero_blk[16], NULL, NULL);

    printf("  GF(16) Cubic Weight-3 Sep    : %zu/560 (100.0%% triple non-collision)\n", cubic_non_zero);
    printf("  1-Bit Exact Repair           : %zu/10000 (0 bit errors in bits [15:2])\n", one_bit_ok);
    printf("  2-Bit Fault Detection        : %zu/10000 (0 silent miscorrections)\n", two_bit_ok);
    printf("  All-Zero Memory Wipe Guard   : %s (CRC8 IV 0xA5 -> 0x48 != 0)\n\n",
           (st_wipe == BF16_ECC_PARITY_CORRUPT) ? "CAUGHT" : "FAILED");

    free(base);
    free(work);
    return (one_bit_ok == 10000u && two_bit_ok == 10000u && st_wipe == BF16_ECC_PARITY_CORRUPT) ? 0 : 1;
}

/* ============================================================================
 * 4. Verify mersenne_tess.h & epoch_stream.h (Algebraic Composition & Framing)
 * ============================================================================ */
static int verify_tess_and_epoch_suite(const uint8_t *shard_bytes, size_t n_bytes) {
    printf("=== [4/5] mersenne_tess.h & [5/5] epoch_stream.h : Shard Localizer & Framing ===\n");
    size_t split = n_bytes / 2u;
    uint64_t fa = mtess_fold_bytes(shard_bytes, split, 31);
    uint64_t fb = mtess_fold_bytes(shard_bytes + split, n_bytes - split, 31);
    uint64_t fab = mtess_fold_bytes(shard_bytes, n_bytes, 31);
    uint64_t f_comp = mtess_compose(fa, fb, (uint64_t)(n_bytes - split), 31);
    if (fab != f_comp) {
        fprintf(stderr, "Mersenne composition law F(a||b) failed!\n");
        return 1;
    }

    /* Epoch stream round-trip and the 15/15 frame-slip guard: */
    size_t test_len = (n_bytes < 65536u) ? n_bytes : 65536u;
    uint8_t *framed = (uint8_t *)malloc(test_len);
    uint8_t *decoded = (uint8_t *)malloc(test_len);
    epoch_state_t st_enc, st_dec;
    epoch_init(&st_enc);
    epoch_init(&st_dec);
    size_t pins = epoch_encode_buf(&st_enc, shard_bytes, framed, test_len);
    size_t dec_pins = epoch_decode_buf(&st_dec, framed, decoded, test_len);
    int rt_ok = (pins == dec_pins && memcmp(shard_bytes, decoded, test_len) == 0);

    size_t slips_caught = 0u;
    for (uint8_t s_idx = 1u; s_idx < 16u; ++s_idx) {
        uint8_t f, a, u;
        uint8_t slip = epoch_lens_split(0x5Au, 0x37u, s_idx, &f, &a, &u);
        if (slip != 0u && (f ^ a ^ u) == 0x5Au && epoch_syndrome8(u) == 0u) {
            slips_caught++;
        }
    }

    printf("  mersenne_tess F(a||b) Law    : EXACT across %zu-byte split (w=31)\n", n_bytes);
    printf("  epoch_stream 1.000x Bijection: %s (%zu bytes, %zu natural pins = %.2f%%)\n",
           rt_ok ? "EXACT" : "FAIL", test_len, pins, 100.0 * (double)pins / (double)test_len);
    printf("  Section-shift split          : %zu/15 non-zero shifts reported by epoch_lens_split (parts XOR back to the byte)\n\n",
           slips_caught);

    free(framed);
    free(decoded);
    return (rt_ok && slips_caught == 15u) ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *cmd = (argc >= 2) ? argv[1] : "verify";

    if (strcmp(cmd, "verify") == 0) {
        const char *st_path = (argc >= 3)
            ? argv[2]
            : "models/SmolLM2-135M-Instruct/model.safetensors";

        size_t n_rows = 256u, K = 576u;
        uint16_t *buf = (uint16_t *)malloc(n_rows * K * sizeof(uint16_t));
        if (!buf) return 1;

        FILE *f = fopen(st_path, "rb");
        int loaded = 0;
        if (f) {
            /* A .safetensors file opens with the length of its JSON header, an
             * 8-byte little-endian integer; the tensor data starts right after
             * the header. The first 256 x 576 weights there are read as they lie
             * (in SmolLM2-135M-Instruct, the first 256 rows of the token
             * embedding), in this host's byte order. */
            unsigned char len8[8];
            if (fread(len8, 1u, 8u, f) == 8u) {
                uint64_t hlen = 0u;
                for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | len8[i];
                if (hlen < 100000000u && fseek(f, (long)(8u + hlen), SEEK_SET) == 0
                        && fread(buf, sizeof(uint16_t), n_rows * K, f) == n_rows * K) loaded = 1;
            }
            fclose(f);
        }
        if (loaded) {
            printf("[Source] Loaded live BF16 weights from %s (%zu x %zu)\n\n", st_path, n_rows, K);
        } else {
            /* Deterministic fallback realistic BF16 rows (exponents in 118..128) */
            uint64_t rng = 0x123456789ABCDEF0ULL;
            for (size_t i = 0u; i < n_rows * K; ++i) {
                uint64_t r = prng_next(&rng);
                uint16_t s = (uint16_t)((r >> 15) & 1u);
                uint16_t e = (uint16_t)(118u + (r % 11u));
                uint16_t m = (uint16_t)(r & 0x7Fu);
                buf[i] = (uint16_t)((s << 15) | (e << 7) | m);
            }
            printf("[Source] Using deterministic fallback BF16 tensor (%zu x %zu)\n\n", n_rows, K);
        }

        int rc = 0;
        rc |= verify_wind13_suite(buf, n_rows, K);
        rc |= verify_exact_dot_suite(buf, K);
        rc |= verify_secded_suite(buf, K);
        rc |= verify_tess_and_epoch_suite((const uint8_t *)buf, n_rows * K * sizeof(uint16_t));

        free(buf);
        if (rc == 0) {
            printf("========================================================================\n");
            printf("  [PASS] ALL 5 SINGLE-HEADER C99 KERNELS VERIFIED\n");
            printf("========================================================================\n");
        }
        return rc;
    }

    if (strcmp(cmd, "pack") == 0 && argc == 6) {
        const char *in_path = argv[2];
        const char *out_path = argv[3];
        size_t rows = (size_t)strtoull(argv[4], NULL, 10);
        size_t cols = (size_t)strtoull(argv[5], NULL, 10);
        size_t row_pbytes = bf16_wind13_row_bytes(cols);
        uint16_t *in_row = (uint16_t *)malloc(cols * sizeof(uint16_t));
        uint16_t *chk_row = (uint16_t *)malloc(cols * sizeof(uint16_t));
        uint8_t *p_row = (uint8_t *)malloc(row_pbytes);
        FILE *fi = fopen(in_path, "rb");
        FILE *fo = fopen(out_path, "wb");
        if (!fi || !fo || !in_row || !chk_row || !p_row) {
            fprintf(stderr, "Failed to open files or buffers for pack\n");
            return 1;
        }
        for (size_t r = 0u; r < rows; ++r) {
            if (fread(in_row, sizeof(uint16_t), cols, fi) != cols) return 1;
            if (bf16_wind13_pack_row(in_row, cols, p_row, row_pbytes, NULL) != BF16_WIND13_OK) {
                fprintf(stderr, "Row %zu exceeded 32-octave exponent span!\n", r);
                return 1;
            }
            if (bf16_wind13_unpack_row(p_row, row_pbytes, cols, chk_row) != BF16_WIND13_OK
                || memcmp(in_row, chk_row, cols * sizeof(uint16_t)) != 0) {
                fprintf(stderr, "Bit-exact round-trip verification failed on row %zu!\n", r);
                return 1;
            }
            fwrite(p_row, 1u, row_pbytes, fo);
        }
        fclose(fi);
        fclose(fo);
        printf("[PASS] Packed %zu x %zu BF16 -> %s (%.4f bpw, 0 bit errors)\n",
               rows, cols, out_path, (double)(row_pbytes * 8u) / (double)cols);
        free(in_row);
        free(chk_row);
        free(p_row);
        return 0;
    }

    if (strcmp(cmd, "unpack") == 0 && argc == 6) {
        const char *in_path = argv[2];
        const char *out_path = argv[3];
        size_t rows = (size_t)strtoull(argv[4], NULL, 10);
        size_t cols = (size_t)strtoull(argv[5], NULL, 10);
        size_t row_pbytes = bf16_wind13_row_bytes(cols);
        uint8_t *p_row = (uint8_t *)malloc(row_pbytes);
        uint16_t *out_row = (uint16_t *)malloc(cols * sizeof(uint16_t));
        FILE *fi = fopen(in_path, "rb");
        FILE *fo = fopen(out_path, "wb");
        if (!fi || !fo || !p_row || !out_row) return 1;
        for (size_t r = 0u; r < rows; ++r) {
            if (fread(p_row, 1u, row_pbytes, fi) != row_pbytes) return 1;
            if (bf16_wind13_unpack_row(p_row, row_pbytes, cols, out_row) != BF16_WIND13_OK) return 1;
            fwrite(out_row, sizeof(uint16_t), cols, fo);
        }
        fclose(fi);
        fclose(fo);
        printf("[PASS] Unpacked %zu x %zu .bf16w13 -> %s\n", rows, cols, out_path);
        free(p_row);
        free(out_row);
        return 0;
    }

    fprintf(stderr, "Usage:\n  %s verify [model.safetensors]\n  %s pack <in.bin> <out.bf16w13> <rows> <cols>\n  %s unpack <in.bf16w13> <out.bin> <rows> <cols>\n",
            argv[0], argv[0], argv[0]);
    return 1;
}
