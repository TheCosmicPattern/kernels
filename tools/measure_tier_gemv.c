/*
 * measure_tier_gemv.c -- measure a BF16 output head or tied token embedding
 *                        against little-endian binary32 activations.
 *
 *   cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude -o measure_tier_gemv \
 *      tools/measure_tier_gemv.c
 *   ./measure_tier_gemv model.safetensors hidden.f32 [min_tiers]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tier_gemv.h"

#include "../src/tensor_file.h"

int main(int argc, char **argv) {
    size_t min_tiers = 3u;
    if (argc < 3 || argc > 4 || (argc == 4 && !kernel_count_arg(argv[3], &min_tiers))) {
        fprintf(stderr, "usage: %s model.safetensors hidden.f32 [min_tiers]\n", argv[0]);
        return 2;
    }
    size_t V = 0, D = 0;
    uint16_t *W = kernel_load_matrix(argv[1], &V, &D);
    if (!W) {
        fprintf(stderr, "no bfloat16 lm_head.weight or model.embed_tokens.weight in %s\n", argv[1]);
        return 1;
    }
    size_t Q = 0;
    uint32_t *X = kernel_load_inputs(argv[2],D,&Q);
    if (!X) { free(W); fprintf(stderr,"expected complete, nonempty binary32 rows\n"); return 1; }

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
