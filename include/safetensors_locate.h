/*
 * safetensors_locate.h -- Locate a tensor's exact byte range, dtype and shape
 *                         inside a .safetensors buffer, with no JSON library,
 *                         no allocation or mutation. C99, stddef.h/stdint.h.
 *
 * The format:
 *   A .safetensors file is an 8-byte little-endian header length N, then N
 *   bytes of a flat JSON object, then the tensor data. Each entry of the JSON
 *   object is "name": {"dtype": "...", "shape": [..], "data_offsets": [b, e]},
 *   with one optional "__metadata__": {string: string} entry. A tensor's bytes
 *   are buf[8 + N + b .. 8 + N + e).
 *
 * What this header is for:
 *   Finding where a tensor's bytes are, so an exact-arithmetic kernel (the rest
 *   of this repository) can read them, without pulling in a JSON parser and
 *   without the two ways an ad-hoc byte scan gets it wrong:
 *     - it matches the name as a KEY ("name": {), so a tensor name that also
 *       occurs as a string VALUE (for example inside "__metadata__") is not
 *       mistaken for the tensor (examples/safetensors_locate_example.c shows a
 *       naive substring scan returning the wrong offset where this does not);
 *     - scans are bounded by the supplied buffer length; required tensor
 *       fields, shape products and byte ranges are checked.
 *
 * This is not a complete JSON/file validator. Escaped names compare as raw
 * bytes rather than decoded Unicode. Unknown fields are skipped and unknown
 * dtypes have no element-size check. Callers needing those properties must
 * validate them separately. See docs/safetensors_locate.md.
 *
 * It reads the buffer where it lies (an mmap is ideal): it never copies it,
 * never writes it, and needs no terminating NUL.
 *
 * Dependencies: <stddef.h>, <stdint.h> only (C99, zero libc calls).
 * License: Apache-2.0
 */
#ifndef SAFETENSORS_LOCATE_H
#define SAFETENSORS_LOCATE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef ST_MAX_RANK
#define ST_MAX_RANK 8
#endif

typedef enum {
    ST_OK            = 0,
    ST_ERR_ARG       = 1, /* a null pointer argument                               */
    ST_ERR_TRUNCATED = 2, /* fewer than the 8 bytes that hold the header length    */
    ST_ERR_HEADER    = 3, /* the header length does not fit the buffer             */
    ST_NOT_FOUND     = 4, /* no top-level key equal to the name (also: no more)    */
    ST_ERR_MALFORMED = 5, /* the JSON is not well formed, or shape/dtype/offsets   */
                          /*   are inconsistent with the declared byte range       */
    ST_ERR_BOUNDS    = 6, /* data_offsets fall outside the tensor-data region      */
    ST_ERR_RANK      = 7  /* shape does not fit the configured ST_MAX_RANK        */
} st_status_t;

typedef enum {
    ST_DTYPE_UNKNOWN = 0,
    ST_DTYPE_BOOL, ST_DTYPE_U8, ST_DTYPE_I8,
    ST_DTYPE_F8_E5M2, ST_DTYPE_F8_E4M3,
    ST_DTYPE_I16, ST_DTYPE_U16, ST_DTYPE_F16, ST_DTYPE_BF16,
    ST_DTYPE_I32, ST_DTYPE_U32, ST_DTYPE_F32,
    ST_DTYPE_I64, ST_DTYPE_U64, ST_DTYPE_F64
} st_dtype_t;

typedef struct {
    uint64_t    begin;      /* absolute byte offset of the first tensor byte in buf  */
    uint64_t    end;        /* absolute byte offset one past the last tensor byte    */
    st_dtype_t  dtype;      /* ST_DTYPE_UNKNOWN for a dtype this header does not name */
    const char *dtype_str;  /* the dtype token, pointing into buf; NOT NUL-terminated */
    size_t      dtype_len;
    const char *name;       /* the tensor name, pointing into buf; NOT NUL-terminated */
    size_t      name_len;
    unsigned    rank;       /* exact number of dimensions, up to ST_MAX_RANK         */
    uint64_t    shape[ST_MAX_RANK];
} st_tensor;

/* The on-disk byte width of a dtype, or 0 if this header does not name it. */
static inline size_t st_dtype_size(st_dtype_t d) {
    switch (d) {
        case ST_DTYPE_BOOL: case ST_DTYPE_U8: case ST_DTYPE_I8:
        case ST_DTYPE_F8_E5M2: case ST_DTYPE_F8_E4M3:
            return 1u;
        case ST_DTYPE_I16: case ST_DTYPE_U16: case ST_DTYPE_F16: case ST_DTYPE_BF16:
            return 2u;
        case ST_DTYPE_I32: case ST_DTYPE_U32: case ST_DTYPE_F32:
            return 4u;
        case ST_DTYPE_I64: case ST_DTYPE_U64: case ST_DTYPE_F64:
            return 8u;
        default:
            return 0u;
    }
}

/* ------------------------------------------------------------------ internals */

static inline int st__eq(const char *a, const char *b, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        if (a[i] != b[i]) return 0;
    }
    return 1;
}

static inline st_dtype_t st__dtype_of(const char *s, size_t n) {
    struct { const char *k; size_t len; st_dtype_t d; } T[] = {
        { "BOOL", 4u, ST_DTYPE_BOOL }, { "U8", 2u, ST_DTYPE_U8 }, { "I8", 2u, ST_DTYPE_I8 },
        { "F8_E5M2", 7u, ST_DTYPE_F8_E5M2 }, { "F8_E4M3", 7u, ST_DTYPE_F8_E4M3 },
        { "I16", 3u, ST_DTYPE_I16 }, { "U16", 3u, ST_DTYPE_U16 },
        { "F16", 3u, ST_DTYPE_F16 }, { "BF16", 4u, ST_DTYPE_BF16 },
        { "I32", 3u, ST_DTYPE_I32 }, { "U32", 3u, ST_DTYPE_U32 }, { "F32", 3u, ST_DTYPE_F32 },
        { "I64", 3u, ST_DTYPE_I64 }, { "U64", 3u, ST_DTYPE_U64 }, { "F64", 3u, ST_DTYPE_F64 }
    };
    for (size_t i = 0u; i < sizeof T / sizeof T[0]; ++i) {
        if (T[i].len == n && st__eq(T[i].k, s, n)) return T[i].d;
    }
    return ST_DTYPE_UNKNOWN;
}

/* Read a little-endian uint64 from eight bytes. */
static inline uint64_t st__rd_u64le(const uint8_t *p) {
    uint64_t v = 0u;
    for (int i = 7; i >= 0; --i) v = (v << 8) | (uint64_t)p[i];
    return v;
}

/* Advance *pp over JSON whitespace, staying strictly within [*pp, end). */
static inline void st__ws(const uint8_t **pp, const uint8_t *end) {
    const uint8_t *p = *pp;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    *pp = p;
}

/* Parse a JSON string beginning at *pp (which must point at '"'). On success
 * sets (*s, *n) to the unescaped-span start and byte length (escapes are kept
 * as written), advances *pp past the
 * closing quote, and returns 1. Returns 0 (and leaves *pp) on any malformation
 * or if the string runs past end. */
static inline int st__str(const uint8_t **pp, const uint8_t *end,
                          const char **s, size_t *n) {
    const uint8_t *p = *pp;
    if (p >= end || *p != '"') return 0;
    ++p;
    const uint8_t *start = p;
    while (p < end && *p != '"') {
        if (*p == '\\') {        /* skip an escape pair, bounded */
            if (end - p < 2) return 0;
            p += 2;
        } else {
            if (*p < 0x20u) return 0;
            ++p;
        }
    }
    if (p >= end) return 0;      /* no closing quote before end */
    *s = (const char *)start;
    *n = (size_t)(p - start);
    *pp = p + 1;                 /* past the closing quote */
    return 1;
}

/* Parse a JSON unsigned integer at *pp into *out, rejecting overflow. Returns 1
 * on at least one digit consumed, else 0. */
static inline int st__u64(const uint8_t **pp, const uint8_t *end, uint64_t *out) {
    const uint8_t *p = *pp;
    if (p >= end || *p < '0' || *p > '9') return 0;
    uint64_t v = 0u;
    int any = 0;
    if (*p == '0' && end - p > 1 && p[1] >= '0' && p[1] <= '9') return 0;
    while (p < end && *p >= '0' && *p <= '9') {
        uint64_t d = (uint64_t)(*p - '0');
        if (v > (UINT64_MAX - d) / 10u) return 0; /* overflow */
        v = v * 10u + d;
        any = 1;
        ++p;
    }
    if (!any) return 0;
    *out = v;
    *pp = p;
    return 1;
}

/* Skip one JSON value at *pp (object, array, string, number, true/false/null),
 * staying within [*pp, end) and respecting strings and nesting. Returns 1 on
 * success, 0 if the value runs past end or is malformed. */
static inline int st__skip_value(const uint8_t **pp, const uint8_t *end) {
    const uint8_t *p = *pp;
    st__ws(&p, end);
    if (p >= end) return 0;
    if (*p == '{' || *p == '[') {
        int depth = 0;
        while (p < end) {
            uint8_t c = *p;
            if (c == '"') {
                const char *s; size_t n;
                if (!st__str(&p, end, &s, &n)) return 0;
                continue;
            }
            if (c == '{' || c == '[') ++depth;
            else if (c == '}' || c == ']') {
                --depth;
                if (depth == 0) { *pp = p + 1; return 1; }
            }
            ++p;
        }
        return 0;
    }
    if (*p == '"') {
        const char *s; size_t n;
        if (!st__str(&p, end, &s, &n)) return 0;
        *pp = p;
        return 1;
    }
    /* number, true, false, null: run of non-structural, non-whitespace bytes */
    while (p < end && *p != ',' && *p != '}' && *p != ']'
           && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
    *pp = p;
    return 1;
}

/* Parse a JSON array of unsigned integers at *pp into out[0..cap), setting
 * *rank to how many were present (which may exceed cap; only cap are stored).
 * Returns 1 on a well-formed array, 0 otherwise. */
static inline int st__uint_array(const uint8_t **pp, const uint8_t *end,
                                 uint64_t *out, unsigned cap, unsigned *count) {
    const uint8_t *p = *pp;
    st__ws(&p, end);
    if (p >= end || *p != '[') return 0;
    ++p;
    unsigned k = 0u;
    st__ws(&p, end);
    if (p < end && *p == ']') { *pp = p + 1; *count = 0u; return 1; }
    for (;;) {
        st__ws(&p, end);
        uint64_t v = 0u;
        if (!st__u64(&p, end, &v)) return 0;
        if (k < cap) out[k] = v;
        ++k;
        st__ws(&p, end);
        if (p >= end) return 0;
        if (*p == ',') { ++p; continue; }
        if (*p == ']') { ++p; break; }
        return 0;
    }
    *pp = p;
    *count = k;
    return 1;
}

/* Parse the tensor object beginning at obj[0]=='{' into *out, given the base
 * offset of tensor data and the data region length. Advances *pp past the
 * object. Validates the declared byte range against the data region and, when
 * dtype and shape are both known, against shape * dtype_size. */
static inline st_status_t st__tensor_object(const uint8_t **pp, const uint8_t *end,
                                            uint64_t data_base, uint64_t data_len,
                                            st_tensor *out) {
    const uint8_t *p = *pp;
    if (p >= end || *p != '{') return ST_ERR_MALFORMED;
    ++p;

    out->dtype = ST_DTYPE_UNKNOWN;
    out->dtype_str = NULL;
    out->dtype_len = 0u;
    out->rank = 0u;
    for (unsigned i = 0u; i < ST_MAX_RANK; ++i) out->shape[i] = 0u;

    int have_offsets = 0, have_shape = 0, have_dtype = 0;
    uint64_t off0 = 0u, off1 = 0u;
    unsigned shape_count = 0u;

    st__ws(&p, end);
    if (p < end && *p == '}') { *pp = p + 1; return ST_ERR_MALFORMED; } /* empty */
    for (;;) {
        st__ws(&p, end);
        const char *key; size_t klen;
        if (!st__str(&p, end, &key, &klen)) return ST_ERR_MALFORMED;
        st__ws(&p, end);
        if (p >= end || *p != ':') return ST_ERR_MALFORMED;
        ++p;
        st__ws(&p, end);

        if (klen == 5u && st__eq(key, "dtype", 5u)) {
            if (have_dtype++) return ST_ERR_MALFORMED;
            const char *s; size_t n;
            if (!st__str(&p, end, &s, &n)) return ST_ERR_MALFORMED;
            out->dtype_str = s;
            out->dtype_len = n;
            out->dtype = st__dtype_of(s, n);
        } else if (klen == 5u && st__eq(key, "shape", 5u)) {
            if (have_shape) return ST_ERR_MALFORMED;
            if (!st__uint_array(&p, end, out->shape, ST_MAX_RANK, &shape_count))
                return ST_ERR_MALFORMED;
            have_shape = 1;
        } else if (klen == 12u && st__eq(key, "data_offsets", 12u)) {
            if (have_offsets) return ST_ERR_MALFORMED;
            uint64_t ends[2]; unsigned c = 0u;
            if (!st__uint_array(&p, end, ends, 2u, &c) || c != 2u)
                return ST_ERR_MALFORMED;
            off0 = ends[0];
            off1 = ends[1];
            have_offsets = 1;
        } else {
            if (!st__skip_value(&p, end)) return ST_ERR_MALFORMED;
        }

        st__ws(&p, end);
        if (p >= end) return ST_ERR_MALFORMED;
        if (*p == ',') { ++p; continue; }
        if (*p == '}') { ++p; break; }
        return ST_ERR_MALFORMED;
    }

    if (!have_offsets || !have_dtype || !have_shape) return ST_ERR_MALFORMED;
    if (off0 > off1 || off1 > data_len) return ST_ERR_BOUNDS;

    if (shape_count > ST_MAX_RANK) return ST_ERR_RANK;
    out->rank = shape_count;

    /* When the dtype is known and the whole shape fit, the declared byte span
     * must equal the element count times the element size. */
    size_t dsz = st_dtype_size(out->dtype);
    if (have_shape && dsz != 0u && shape_count <= ST_MAX_RANK) {
        uint64_t elems = 1u;
        int empty = 0;
        for (unsigned i = 0u; i < shape_count; ++i)
            if (!out->shape[i]) empty = 1;
        if (empty) elems = 0;
        for (unsigned i = 0u; i < shape_count; ++i) {
            if (empty) break;
            if (elems > UINT64_MAX / out->shape[i]) return ST_ERR_MALFORMED;
            elems *= out->shape[i];
        }
        if (elems > UINT64_MAX / (uint64_t)dsz) return ST_ERR_MALFORMED;
        if (elems * (uint64_t)dsz != off1 - off0) return ST_ERR_MALFORMED;
    }

    out->begin = data_base + off0;
    out->end   = data_base + off1;
    *pp = p;
    return ST_OK;
}

/* Shared walk of the top-level object. name != NULL: stop at the key equal to
 * (name, name_len). name == NULL: yield each tensor entry in turn, resuming
 * from *io_cursor (0 to start); "__metadata__" is skipped. On a returned
 * tensor *io_cursor is advanced past it. */
static inline st_status_t st__walk(const uint8_t *buf, size_t len,
                                   const char *name, size_t name_len,
                                   size_t *io_cursor, st_tensor *out) {
    if (!buf || !out || (!name && !io_cursor)) return ST_ERR_ARG;
    if (len < 8u) return ST_ERR_TRUNCATED;

    uint64_t hlen = st__rd_u64le(buf);
    if (hlen > (uint64_t)len - 8u) return ST_ERR_HEADER;

    const uint8_t *meta_end = buf + 8u + (size_t)hlen;
    const uint64_t data_base = 8u + hlen;
    const uint64_t data_len = (uint64_t)len - data_base;

    const uint8_t *p;
    size_t start = io_cursor ? *io_cursor : 0u;
    if (start == 0u) {
        p = buf + 8u;
        st__ws(&p, meta_end);
        if (p >= meta_end || *p != '{') return ST_ERR_MALFORMED;
        ++p;
    } else {
        if (start < 9u || start > (size_t)(8u + hlen)) return ST_ERR_MALFORMED;
        p = buf + start;      /* just past the previous value: ws / ',' / '}' */
    }

    int separator = start != 0u;
    for (;;) {
        st__ws(&p, meta_end);
        if (p >= meta_end) return ST_ERR_MALFORMED;
        if (*p == '}') {
            ++p;
            st__ws(&p, meta_end);
            return p == meta_end ? ST_NOT_FOUND : ST_ERR_MALFORMED;
        }
        if (separator) {
            if (*p != ',') return ST_ERR_MALFORMED;
            ++p;
            st__ws(&p, meta_end);
        }
        if (p >= meta_end) return ST_ERR_MALFORMED;

        const char *key; size_t klen;
        if (!st__str(&p, meta_end, &key, &klen)) return ST_ERR_MALFORMED;
        st__ws(&p, meta_end);
        if (p >= meta_end || *p != ':') return ST_ERR_MALFORMED;
        ++p;
        st__ws(&p, meta_end);
        if (p >= meta_end) return ST_ERR_MALFORMED;

        int is_object = (*p == '{');
        int is_meta   = (klen == 12u && st__eq(key, "__metadata__", 12u));
        int want = name ? (klen == name_len && st__eq(key, name, name_len))
                        : (is_object && !is_meta);

        if (want && name && !is_object) return ST_ERR_MALFORMED; /* named key is not a tensor */

        if (want) {
            st_status_t s = st__tensor_object(&p, meta_end, data_base, data_len, out);
            out->name = key;
            out->name_len = klen;
            if (io_cursor) *io_cursor = (size_t)(p - buf);
            return s;
        }
        if (!st__skip_value(&p, meta_end)) return ST_ERR_MALFORMED;
        separator = 1;
    }
}

/* ------------------------------------------------------------------ public API */

/* The header length (the JSON metadata byte count) from the first 8 bytes. */
static inline st_status_t st_header_len(const uint8_t *buf, size_t len, uint64_t *out) {
    if (!buf || !out) return ST_ERR_ARG;
    if (len < 8u) return ST_ERR_TRUNCATED;
    uint64_t hlen = st__rd_u64le(buf);
    if (hlen > (uint64_t)len - 8u) return ST_ERR_HEADER;
    *out = hlen;
    return ST_OK;
}

/* Locate the tensor named (name, name_len) and fill *out (begin, end, dtype,
 * shape). ST_NOT_FOUND if there is no such top-level key. */
static inline st_status_t st_locate(const uint8_t *buf, size_t len,
                                    const char *name, size_t name_len,
                                    st_tensor *out) {
    if (!name) return ST_ERR_ARG;
    return st__walk(buf, len, name, name_len, NULL, out);
}

/* Yield the next tensor entry, resuming from *cursor (set it to 0 before the
 * first call). Returns ST_OK and advances *cursor, or ST_NOT_FOUND at the end.
 * "__metadata__" is skipped. */
static inline st_status_t st_next(const uint8_t *buf, size_t len,
                                  size_t *cursor, st_tensor *out) {
    if (!cursor) return ST_ERR_ARG;
    return st__walk(buf, len, NULL, 0u, cursor, out);
}

#ifdef __cplusplus
}
#endif

#endif /* SAFETENSORS_LOCATE_H */
