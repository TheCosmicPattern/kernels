/*
 * measure_argmax.c -- argmax_prescreen.h on a real model's output-vocabulary
 * projection, every answer settled exactly and checked against the exact
 * argmax over every row.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o measure_argmax tools/measure_argmax.c
 *   ./measure_argmax model.safetensors hidden.f32 [k1 k2] [--no-full]
 *
 * The matrix is the tensor named lm_head.weight, or model.embed_tokens.weight
 * when the model ties the two (SmolLM2 does). hidden.f32 holds float32 rows of
 * the model's width, as tools/hidden_states.py writes them. k1 and k2 default
 * to 44% and 67% of the width, as in the research version. For each row of
 * hidden.f32 it prints nothing; at the end it prints the survivors, the share
 * of products used, and how many answers equal the exact argmax over all rows
 * (that check settles every row exactly, about 3.6 s per input for a 49,152 x
 * 576 matrix; --no-full skips it).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "argmax_prescreen.h"
#include "exact_dot_f40.h"

static unsigned long long field_uints(const char *obj, const char *end, const char *key, unsigned long long *out, int cap) {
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
        } else p++;
    }
    return (unsigned long long)k;
}

static uint16_t *load_matrix(const char *path, size_t *V, size_t *D) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char l8[8];
    if (fread(l8, 1, 8, f) != 8) { fclose(f); return NULL; }
    unsigned long long n = 0;
    for (int i = 7; i >= 0; --i) n = (n << 8) | l8[i];
    if (n > 100000000u) { fclose(f); return NULL; }
    char *h = malloc(n + 1);
    if (!h || fread(h, 1, n, f) != n) { free(h); fclose(f); return NULL; }
    h[n] = 0;
    const char *names[2] = { "\"lm_head.weight\"", "\"model.embed_tokens.weight\"" };
    uint16_t *W = NULL;
    for (int t = 0; t < 2 && !W; ++t) {
        const char *k = strstr(h, names[t]);
        if (!k) continue;
        const char *o = strchr(k, '{'), *e = o ? strchr(o, '}') : NULL;
        if (!o || !e || !strstr(o, "\"BF16\"") || strstr(o, "\"BF16\"") > e) continue;
        unsigned long long sh[2], off[2];
        if (field_uints(o, e, "\"shape\"", sh, 2) != 2 || field_uints(o, e, "\"data_offsets\"", off, 2) != 2) continue;
        if (off[1] - off[0] != sh[0] * sh[1] * 2u) continue;
        W = malloc(off[1] - off[0]);
        if (!W || fseek(f, (long)(8 + n + off[0]), SEEK_SET) != 0
                || fread(W, 2, sh[0] * sh[1], f) != sh[0] * sh[1]) { free(W); W = NULL; continue; }
        *V = (size_t)sh[0]; *D = (size_t)sh[1];
    }
    free(h); fclose(f);
    return W;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.safetensors hidden.f32 [k1 k2] [--no-full]\n", argv[0]); return 2; }
    int full_check = !(argc > 3 && strcmp(argv[argc - 1], "--no-full") == 0);
    size_t V = 0, D = 0;
    uint16_t *W = load_matrix(argv[1], &V, &D);
    if (!W) { fprintf(stderr, "no bfloat16 lm_head.weight or model.embed_tokens.weight in %s\n", argv[1]); return 1; }
    size_t k1 = (D * 44 + 50) / 100, k2 = (D * 67 + 50) / 100;
    if (argc >= 5 && argv[3][0] != '-') { k1 = (size_t)strtoul(argv[3], NULL, 10); k2 = (size_t)strtoul(argv[4], NULL, 10); }

    FILE *hf = fopen(argv[2], "rb");
    if (!hf) { fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }
    fseek(hf, 0, SEEK_END); long hb = ftell(hf); fseek(hf, 0, SEEK_SET);
    size_t Q = (size_t)hb / (D * 4);
    float *X = malloc(Q * D * 4);
    if (!X || fread(X, 4, Q * D, hf) != Q * D) { fprintf(stderr, "short read of %s\n", argv[2]); return 1; }
    fclose(hf);

    double *mean = malloc(D * 8), *cn2 = malloc(V * 8), *wn = malloc(V * 8), *xd = malloc(D * 8), *p = malloc(V * 8), *rem = malloc(V * 8);
    size_t *ord = malloc(D * sizeof(size_t));
    uint32_t *cand = malloc(V * 4);
    exact_f40_t *XF = malloc(D * sizeof(exact_f40_t));
    static exact_dot_scratch_t S;
    apre_table_t T;
    if (apre_prepare(&T, W, V, D, mean, cn2, wn) != APRE_OK) { fprintf(stderr, "prepare failed\n"); return 1; }

    unsigned long long s1 = 0, s2s = 0, s2 = 0, s2max = 0, used = 0, full = 0;
    size_t agree = 0, checked = 0;
    for (size_t q = 0; q < Q; ++q) {
        const float *x = X + q * D;
        size_t n = 0; apre_stats_t st;
        if (apre_screen(&T, x, k1, k2, xd, ord, p, rem, cand, &n, &st) != APRE_OK) { fprintf(stderr, "input %zu refused\n", q); return 1; }
        for (size_t j = 0; j < D; ++j) { uint32_t b; memcpy(&b, &x[j], 4); XF[j] = exact_f40_from_f32_bits(b); }
        /* settle the survivors exactly; ties go to the lowest row */
        size_t pick = 0; double pv = 0;
        for (size_t t = 0; t < n; ++t) {
            exact_f40_t r = exact_dot_bf16_f40(W + (size_t)cand[t] * D, XF, D, &S, NULL);
            uint64_t bits = exact_f40_to_f64_bits(r); double dv; memcpy(&dv, &bits, 8);
            if (t == 0 || dv > pv || (dv == pv && cand[t] < pick)) { pv = dv; pick = cand[t]; }
        }
        s1 += st.stage1_survivors; s2s += st.stage2_survivors; s2 += n; if (n > s2max) s2max = n;
        used += st.macs_screen + (unsigned long long)n * D; full += st.macs_full;
        if (full_check) {
            size_t best = 0; double bv = 0;
            for (size_t v = 0; v < V; ++v) {
                exact_f40_t r = exact_dot_bf16_f40(W + v * D, XF, D, &S, NULL);
                uint64_t bits = exact_f40_to_f64_bits(r); double dv; memcpy(&dv, &bits, 8);
                if (v == 0 || dv > bv) { bv = dv; best = v; }
            }
            checked++; agree += (best == pick);
        }
    }
    printf("matrix %zu x %zu, %zu inputs, k1 = %zu, k2 = %zu\n", V, D, Q, k1, k2);
    printf("rows kept: %.1f after stage 1, %.2f after stage 2, %.3f after stage 3 on average (at most %llu), each settled exactly\n",
           (double)s1 / (double)Q, (double)s2s / (double)Q, (double)s2 / (double)Q, s2max);
    printf("products of a weight and an input, screen and exact settlement together: %.2f%% of the full product (%.2f%% skipped)\n",
           100.0 * (double)used / (double)full, 100.0 - 100.0 * (double)used / (double)full);
    if (full_check) printf("answers equal to the exact argmax over all %zu rows: %zu of %zu\n", V, agree, checked);
    return (full_check && agree != checked) ? 1 : 0;
}
