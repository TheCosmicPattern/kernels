/*
 * measure_safetensors_locate.c -- locate every tensor of a real .safetensors
 *                                 file with safetensors_locate.h and check the
 *                                 result against the format's own guarantees.
 *
 *   cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude \
 *      -o measure_safetensors_locate tools/measure_safetensors_locate.c
 *   ./measure_safetensors_locate model.safetensors [more shards ...]
 *
 * No model weights ship with this repository (see NOTICE); point this at a
 * checkpoint you already have. The file is mmap'd read-only.
 *
 * For each file it enumerates every tensor with st_next, then locates each one
 * again by name with st_locate and checks the two agree; it also checks that
 * the located byte ranges tile the tensor-data region exactly, with no gap and
 * no overlap (which the safetensors format guarantees). It prints the tensor
 * count, the bytes covered, whether the checks held, and the enumeration rate.
 *
 * This tool uses POSIX mmap and clock_gettime. The Makefile's tools and
 * check-tools targets build it and exercise it on small generated files.
 */
#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 199309L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "safetensors_locate.h"

typedef struct { uint64_t begin, end; } range_t;

static int cmp_range(const void *a, const void *b) {
    const range_t *x = a, *y = b;
    if (x->begin != y->begin) return x->begin < y->begin ? -1 : 1;
    return x->end < y->end ? -1 : x->end > y->end;
}

static double now_s(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return -1.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int measure_one(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size <= 0 || (uintmax_t)sb.st_size > SIZE_MAX) { close(fd); fprintf(stderr, "cannot stat %s\n", path); return 1; }
    size_t len = (size_t)sb.st_size;
    const uint8_t *buf = (const uint8_t *)mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (buf == MAP_FAILED) { fprintf(stderr, "cannot mmap %s\n", path); return 1; }

    uint64_t hlen = 0u;
    if (st_header_len(buf, len, &hlen) != ST_OK) {
        fprintf(stderr, "%s: not a safetensors file (bad header length)\n", path);
        munmap((void *)buf, len);
        return 1;
    }
    const uint64_t data_base = 8u + hlen;

    /* Pass 1: enumerate, collecting ranges, and locate each again by name. */
    size_t cap = 4096u, nt = 0u;
    range_t *rs = (range_t *)malloc(cap * sizeof *rs);
    if (!rs) { munmap((void *)buf, len); return 1; }
    size_t cur = 0u;
    st_tensor t;
    int locate_agrees = 1;
    st_status_t s;
    while ((s = st_next(buf, len, &cur, &t)) == ST_OK) {
        if (nt == cap) {
            if (cap > SIZE_MAX / sizeof(*rs) / 2u) { free(rs); munmap((void *)buf,len); return 1; }
            cap *= 2u;
            range_t *g = realloc(rs,cap*sizeof(*rs));
            if (!g) { free(rs); munmap((void *)buf,len); return 1; }
            rs = g;
        }
        rs[nt].begin = t.begin;
        rs[nt].end = t.end;
        ++nt;
        st_tensor u;
        if (st_locate(buf,len,t.name,t.name_len,&u) != ST_OK ||
            u.begin != t.begin || u.end != t.end || u.rank != t.rank || u.dtype != t.dtype)
            locate_agrees = 0;
    }
    if (s != ST_NOT_FOUND) {
        fprintf(stderr, "%s: enumeration stopped with status %d\n", path, (int)s);
        free(rs); munmap((void *)buf, len);
        return 1;
    }

    /* Check the ranges tile [data_base, len) exactly. */
    qsort(rs, nt, sizeof *rs, cmp_range);
    int tiles = 1;
    uint64_t covered = 0u, cursor = data_base;
    for (size_t i = 0u; i < nt; ++i) {
        if (rs[i].begin != cursor) tiles = 0;      /* gap or overlap */
        covered += rs[i].end - rs[i].begin;
        cursor = rs[i].end;
    }
    if (cursor != (uint64_t)len) tiles = 0;

    /* Time repeated enumeration. Named lookup was checked above, not timed. */
    const int reps = 200;
    double t0 = now_s();
    uint64_t sink = 0u;
    for (int r = 0; nt && r < reps; ++r) {
        size_t c2 = 0u;
        st_tensor v;
        while (st_next(buf, len, &c2, &v) == ST_OK) sink += v.begin;
    }
    double t1 = now_s();

    printf("%s\n", path);
    printf("  tensors enumerated     : %zu\n", nt);
    printf("  header (JSON) bytes    : %llu\n", (unsigned long long)hlen);
    printf("  tensor-data bytes      : %llu (covered by located ranges: %llu)\n",
           (unsigned long long)((uint64_t)len - data_base), (unsigned long long)covered);
    printf("  locate==enumerate      : %s\n", !nt ? "no tensors to compare" :
           locate_agrees ? "yes, for every tensor" : "NO -- MISMATCH");
    printf("  ranges tile data region: %s\n", tiles ? "yes, no gap and no overlap" : "NO -- gap or overlap");
    if (!nt) puts("  enumeration rate       : undefined (no tensors)");
    else if (t0 < 0.0 || t1 <= t0) puts("  enumeration rate       : unavailable (no positive measured interval)");
    else {
        double per = (t1 - t0) / ((double)reps * (double)nt);
        printf("  enumeration rate       : %.1f ns/tensor (%.2f M tensors/s), checksum %llu\n",
               per * 1e9, 1e-6 / per, (unsigned long long)sink);
    }

    free(rs);
    munmap((void *)buf, len);
    return (locate_agrees && tiles) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.safetensors [more shards ...]\n", argv[0]);
        return 2;
    }
    int rc = 0;
    for (int i = 1; i < argc; ++i) rc |= measure_one(argv[i]);
    return rc;
}
