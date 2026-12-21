/*
 * safetensors_locate_example.c -- standalone verification and failing-twin
 *                                 suite for safetensors_locate.h.
 *
 *   cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude -o safetensors_locate_example \
 *      examples/safetensors_locate_example.c && ./safetensors_locate_example
 *
 * Every buffer here is built in memory, so the test needs no checkpoint and
 * runs in CI. Tests:
 *   1. Round-trip: three tensors of three dtypes located by name, with exact
 *      begin, end, dtype and shape.
 *   2. Enumeration: st_next yields the three tensors in order and skips
 *      "__metadata__".
 *   3. Failing twin (key vs value): a "__metadata__" string value equal to a
 *      tensor's name, placed before that tensor. A naive substring locator
 *      returns the wrong tensor's offset; st_locate keys on "name": { and
 *      returns the right one.
 *   4. Prefix names: locating "blk" does not match inside "blk.weight".
 *   5. Bounds and malformation: a buffer shorter than 8 bytes, a header length
 *      that overruns the buffer, data_offsets past the data region, and JSON
 *      cut off mid-object each return a status and read no byte past the end.
 *   6. Consistency: a declared byte range that is not shape * dtype_size is
 *      rejected.
 *   7. A name that is not a key returns ST_NOT_FOUND.
 */
#include <stdio.h>
#include <string.h>

#include "safetensors_locate.h"

static unsigned char BUF[8192];

/* Assemble [8-byte LE header length][json][dlen bytes of zero data] into BUF. */
static size_t build(const char *json, size_t dlen) {
    size_t n = strlen(json);
    size_t total = 8u + n + dlen;
    memset(BUF, 0, sizeof BUF);
    for (unsigned i = 0u; i < 8u; ++i) BUF[i] = (unsigned char)((n >> (8u * i)) & 0xFFu);
    memcpy(BUF + 8u, json, n);
    return total;
}

static int line(int ok, const char *what) {
    printf("  %s  %s\n", ok ? "ok    " : "BROKEN", what);
    return ok;
}

/* A deliberately naive locator: find the quoted name anywhere, then the next
 * "data_offsets" after it, and read its first integer. This is the mistake the
 * header is built not to make; it is here only to be shown wrong. */
static long naive_begin(const char *json, const char *qname) {
    const char *at = strstr(json, qname);
    if (!at) return -1;
    const char *d = strstr(at, "\"data_offsets\"");
    if (!d) return -1;
    const char *b = strchr(d, '[');
    if (!b) return -1;
    long v = 0;
    for (const char *p = b + 1; *p >= '0' && *p <= '9'; ++p) v = v * 10 + (*p - '0');
    return v;
}

int main(void) {
    int all = 1;

    /* ---- 1 & 2. Round-trip and enumeration ---- */
    {
        /* f: F32 [2,3] -> 24 B [0,24); weight: BF16 [4] -> 8 B [24,32);
         * idx: I64 [2] -> 16 B [32,48). Data region = 48 B. */
        const char *json =
            "{\"__metadata__\":{\"format\":\"pt\"},"
            "\"f\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]},"
            "\"weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[24,32]},"
            "\"idx\":{\"dtype\":\"I64\",\"shape\":[2],\"data_offsets\":[32,48]}}";
        size_t len = build(json, 48u);
        size_t base = len - 48u; /* 8 + header length */

        st_tensor t;
        all &= line(st_locate(BUF, len, "f", 1u, &t) == ST_OK
                    && t.dtype == ST_DTYPE_F32 && t.rank == 2u
                    && t.shape[0] == 2u && t.shape[1] == 3u
                    && t.begin == base + 0u && t.end == base + 24u,
                    "F32 [2,3] located with exact dtype, shape and byte range");
        all &= line(st_locate(BUF, len, "weight", 6u, &t) == ST_OK
                    && t.dtype == ST_DTYPE_BF16 && t.rank == 1u && t.shape[0] == 4u
                    && t.begin == base + 24u && t.end == base + 32u,
                    "BF16 [4] located with exact byte range");
        all &= line(st_locate(BUF, len, "idx", 3u, &t) == ST_OK
                    && t.dtype == ST_DTYPE_I64 && t.begin == base + 32u && t.end == base + 48u,
                    "I64 [2] located with exact byte range");

        const char *names[] = {"f", "weight", "idx"};
        size_t cur = 0u;
        int in_order = 1;
        for (size_t i = 0; i < sizeof names / sizeof names[0]; ++i) {
            if (st_next(BUF, len, &cur, &t) != ST_OK ||
                t.name_len != strlen(names[i]) || memcmp(t.name, names[i], t.name_len) != 0) {
                in_order = 0;
                break;
            }
        }
        all &= line(in_order && st_next(BUF, len, &cur, &t) == ST_NOT_FOUND,
                    "st_next yields f, weight, idx in header order, skips metadata and reports end");
    }

    /* ---- 3. Failing twin: a metadata value equal to a tensor name ---- */
    {
        /* "__metadata__".note = "weight" occurs (as a value) before the real
         * "weight" tensor. The data region is 32 B: f [0,24), weight [24,32). */
        const char *json =
            "{\"__metadata__\":{\"note\":\"weight\"},"
            "\"f\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]},"
            "\"weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[24,32]}}";
        size_t len = build(json, 32u);
        size_t base = len - 32u;

        st_tensor t;
        int located = (st_locate(BUF, len, "weight", 6u, &t) == ST_OK && t.begin == base + 24u);
        long naive = naive_begin(json, "\"weight\"");
        /* The naive scan lands on the metadata value and then reads f's offsets (0),
         * not weight's (24): it is wrong exactly where st_locate is right. */
        all &= line(located && naive == 0 && (base + 24u) != (size_t)(base + (size_t)naive),
                    "key-vs-value: naive substring scan returns offset 0 (wrong); st_locate returns weight's true range");
    }

    /* ---- 4. Prefix names ---- */
    {
        const char *json =
            "{\"blk.weight\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]},"
            "\"blk\":{\"dtype\":\"F16\",\"shape\":[3],\"data_offsets\":[4,10]}}";
        size_t len = build(json, 10u);
        size_t base = len - 10u;
        st_tensor t;
        all &= line(st_locate(BUF, len, "blk", 3u, &t) == ST_OK
                    && t.shape[0] == 3u && t.begin == base + 4u,
                    "prefix: \"blk\" is not matched inside \"blk.weight\"");
    }

    /* ---- 5. Bounds and malformation (no read past the buffer) ---- */
    {
        const char *json =
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        size_t len = build(json, 4u);
        st_tensor t;
        /* shorter than the 8-byte length prefix */
        all &= line(st_locate(BUF, 4u, "a", 1u, &t) == ST_ERR_TRUNCATED, "buffer under 8 bytes -> ST_ERR_TRUNCATED");
        /* a length that overruns the buffer (pass a length inside the header) */
        all &= line(st_locate(BUF, len - 5u, "a", 1u, &t) == ST_ERR_HEADER, "header length past buffer -> ST_ERR_HEADER");

        const char *oob =
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[999999],\"data_offsets\":[0,3999996]}}";
        size_t lo = build(oob, 48u);
        all &= line(st_locate(BUF, lo, "a", 1u, &t) == ST_ERR_BOUNDS, "data_offsets past the data region -> ST_ERR_BOUNDS");

        const char *cut = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1";  /* no closing */
        size_t lc = build(cut, 0u);
        all &= line(st_locate(BUF, lc, "a", 1u, &t) == ST_ERR_MALFORMED, "JSON cut off mid-object -> ST_ERR_MALFORMED");
    }

    /* ---- 6. Consistency: byte range != shape * dtype_size ---- */
    {
        const char *json =
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,8]}}"; /* 4*4=16 != 8 */
        size_t len = build(json, 48u);
        st_tensor t;
        all &= line(st_locate(BUF, len, "a", 1u, &t) == ST_ERR_MALFORMED,
                    "declared range 8 != shape[4] * F32 size 16 -> ST_ERR_MALFORMED");
    }

    /* ---- 7. Absent name ---- */
    {
        const char *json =
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        size_t len = build(json, 4u);
        st_tensor t;
        all &= line(st_locate(BUF, len, "zzz", 3u, &t) == ST_NOT_FOUND, "a name that is not a key -> ST_NOT_FOUND");
    }

    {
        static const char *bad[] = {
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[18446744073709551615,2],\"data_offsets\":[0,0]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"data_offsets\":[0,0]}}",
            "{\"a\":{\"shape\":[0],\"data_offsets\":[0,0]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[0],\"shape\":[0],\"data_offsets\":[0,0]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[00],\"data_offsets\":[0,0]}}",
            "{\"__metadata__\":{} \"a\":{\"dtype\":\"BF16\",\"shape\":[0],\"data_offsets\":[0,0]}}"
        };
        st_tensor t;
        int refused = 1;
        for (size_t i = 0; i < sizeof bad / sizeof bad[0]; ++i) {
            size_t len = build(bad[i],0);
            refused &= st_locate(BUF,len,"a",1,&t) == ST_ERR_MALFORMED;
        }
        all &= line(refused, "overflow, missing fields, repeated shape, leading zero and missing separator refused");
        size_t len = build("{\"a\":{\"dtype\":\"BF16\",\"shape\":[18446744073709551615,2,0],\"data_offsets\":[0,0]}}",0);
        all &= line(st_locate(BUF,len,"a",1,&t) == ST_OK && t.rank == 3,
                    "a zero dimension makes the whole tensor empty, even after huge dimensions");
        len = build("{\"a\":{\"dtype\":\"BF16\",\"shape\":[0,0,0,0,0,0,0,0,0],\"data_offsets\":[0,0]}}",0);
        all &= line(st_locate(BUF,len,"a",1,&t) == ST_ERR_RANK,
                    "nine dimensions are reported as unsupported, never clipped to eight");
        const uint8_t escape[] = {'"', '\\'};
        const uint8_t *p = escape;
        const char *s; size_t n;
        all &= line(!st__str(&p,escape+2,&s,&n) && p == escape,
                    "a trailing escape leaves the input pointer unchanged");
    }
    printf("%s  all safetensors_locate checks hold.\n", all ? "PASS" : "FAIL");
    return all ? 0 : 1;
}
