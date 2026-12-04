/*
 * measure_tier_gemv.c -- measure tier_gemv.h on any 2D bfloat16 tensor in a
 *                        .safetensors file against float32 activations.
 *
 *   cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude -o measure_tier_gemv \
 *      tools/measure_tier_gemv.c
 *   ./measure_tier_gemv model.safetensors hidden.f32 [min_tiers]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tier_gemv.h"

static unsigned long long tg_field_uints(const char *obj, const char *end, const char *key, unsigned long long *out, int cap) {
    const char *p = strstr(obj, key);
    if (!p || p > end) return 0;
    p = strchr(p, '[');
    int k = 0;
    while (p && p < end && *p != ']') {
        if (*p >= '0' && *p <= '9') {
            unsigned long long v = 0;
            while (*p >= '0' && *p <= '9') v = v * 10u + (unsigned)(*p++ - '0');
            if (k < cap) out[k] = v;
            k++;
        } else {
            p++;
        }
    }
    return (unsigned long long)k;
}

static uint16_t *tg_load_bf16_matrix(const char *path, size_t *V, size_t *D) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char l8[8];
    if (fread(l8, 1, 8, f) != 8) { fclose(f); return NULL; }
    unsigned long long n = 0;
    for (int i = 7; i >= 0; --i) n = (n << 8) | l8[i];
    if (n > 100000000u) { fclose(f); return NULL; }
    char *h = (char *)malloc((size_t)n + 1u);
    if (!h || fread(h, 1, (size_t)n, f) != (size_t)n) { free(h); fclose(f); return NULL; }
    h[n] = '\0';
    const char *names[2] = { "\"lm_head.weight\"", "\"model.embed_tokens.weight\"" };
    uint16_t *W = NULL;
    for (int t = 0; t < 2 && !W; ++t) {
        const char *k = strstr(h, names[t]);
        if (!k) continue;
        const char *o = strchr(k, '{'), *e = o ? strchr(o, '}') : NULL;
        if (!o || !e || !strstr(o, "\"BF16\"") || strstr(o, "\"BF16\"") > e) continue;
        unsigned long long sh[2], off[2];
        if (tg_field_uints(o, e, "\"shape\"", sh, 2) != 2 || tg_field_uints(o, e, "\"data_offsets\"", off, 2) != 2) continue;
        if (off[1] - off[0] != sh[0] * sh[1] * 2u) continue;
        W = (uint16_t *)malloc((size_t)(off[1] - off[0]));
        if (!W || fseek(f, (long)(8u + n + off[0]), SEEK_SET) != 0
                || fread(W, 2, (size_t)(sh[0] * sh[1]), f) != (size_t)(sh[0] * sh[1])) {
            free(W);
            W = NULL;
            continue;
        }
        *V = (size_t)sh[0];
        *D = (size_t)sh[1];
    }
    free(h);
    fclose(f);
    return W;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.safetensors hidden.f32 [min_tiers]\n", argv[0]);
        return 2;
    }
    size_t V = 0, D = 0;
    uint16_t *W = tg_load_bf16_matrix(argv[1], &V, &D);
    if (!W) {
        fprintf(stderr, "no bfloat16 lm_head.weight or model.embed_tokens.weight in %s\n", argv[1]);
        return 1;
    }
    size_t min_tiers = (argc >= 4) ? (size_t)strtoul(argv[3], NULL, 10) : 3u;
    FILE *hf = fopen(argv[2], "rb");
    if (!hf) { free(W); fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }
    fseek(hf, 0, SEEK_END);
    long hb = ftell(hf);
    fseek(hf, 0, SEEK_SET);
    size_t Q = (hb > 0) ? (size_t)hb / (D * 4u) : 0u;
    if (Q == 0u) { fclose(hf); free(W); return 1; }
    uint32_t *X = (uint32_t *)malloc(Q * D * 4u);
    if (!X || fread(X, 4, Q * D, hf) != Q * D) { fclose(hf); free(W); free(X); return 1; }
    fclose(hf);

    int32_t *sx = (int32_t *)malloc(D * sizeof(int32_t));
    uint16_t *ex = (uint16_t *)malloc(D * sizeof(uint16_t));
    tg_i640_t *acc = (tg_i640_t *)malloc(V * sizeof(tg_i640_t));
    size_t *rcnt = (size_t *)malloc(V * sizeof(size_t));
    uint16_t *rtmax = (uint16_t *)malloc(V * sizeof(uint16_t));
    uint8_t *pruned = (uint8_t *)malloc(V * sizeof(uint8_t));
    if (!sx || !ex || !acc || !rcnt || !rtmax || !pruned) {
        fprintf(stderr, "out of memory\n");
        free(W); free(X); free(sx); free(ex); free(acc); free(rcnt); free(rtmax); free(pruned);
        return 1;
    }

    unsigned long long tiers_used = 0ULL, tiers_tot = 0ULL, muls = 0ULL, muls_tot = 0ULL;
    size_t early = 0u;
    for (size_t q = 0u; q < Q; ++q) {
        tg_stats_t st;
        if (tier_gemv_argmax_bits(W, V, D, X + q * D, min_tiers, sx, ex, acc, rcnt, rtmax, pruned, &st) != TG_OK) {
            fprintf(stderr, "tier_gemv error on query %zu\n", q);
            return 1;
        }
        tiers_used += st.tiers_evaluated;
        tiers_tot += st.total_active_tiers;
        muls += st.muls_performed;
        muls_tot += st.muls_full;
        if (st.certified_early) early++;
    }
    printf("matrix %zu x %zu, %zu queries, min_tiers=%zu\n", V, D, Q, min_tiers);
    printf("certified_early=%zu/%zu, avg_tiers=%.2f/%.2f (%.2f%% skipped), muls=%.2f%%\n",
           early, Q,
           (double)tiers_used / (double)Q, (double)tiers_tot / (double)Q,
           tiers_tot ? 100.0 * (1.0 - (double)tiers_used / (double)tiers_tot) : 0.0,
           muls_tot ? 100.0 * (double)muls / (double)muls_tot : 0.0);
    free(W); free(X); free(sx); free(ex); free(acc); free(rcnt); free(rtmax); free(pruned);
    return 0;
}
