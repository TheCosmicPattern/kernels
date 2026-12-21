# `safetensors_locate.h` — locate tensor bytes without a JSON library

One C99 header with `<stddef.h>` and `<stdint.h>` only. It scans a supplied buffer without allocation or mutation and returns a tensor's absolute byte range, dtype and shape. Names are matched as object keys. This is a bounded scanner for the supported fields, rather than a complete JSON or safetensors validator.

## The format, and the two mistakes

A `.safetensors` file is an 8-byte little-endian header length `N`, then `N` bytes of a flat JSON object, then the tensor data:

```text
[ uint64 N ][ N bytes of JSON ][ tensor data ]
 "name": { "dtype": "F32", "shape": [r, c], "data_offsets": [b, e] }, ...
```

Tensor `name` occupies `buf[8 + N + b .. 8 + N + e)`. Reading the offsets without a JSON library is tempting (no dependency, works on the `mmap` directly), and two mistakes follow:

1. **Matching a name as a value, not a key.** A tensor name can also appear as a *string value* — most often inside the optional `"__metadata__"` entry (`"note": "weight"`), or as another tensor's substring. A locator that searches for the quoted name and reads the next `data_offsets` lands on the wrong tensor. `safetensors_locate.h` matches `"name": {` as a key, so a value equal to a name is never mistaken for it. [`examples/safetensors_locate_example.c`](../examples/safetensors_locate_example.c) builds exactly this file and shows a naive substring scan returning offset `0` where `st_locate` returns the tensor's true range.
2. **Reading past the end on malformed input.** A truncated file, a header length that overruns the buffer, or offsets past the data region must be refused, not walked off the end of. Every scan here is bounded by the buffer length; the example feeds each of those and gets a status, and the whole suite is AddressSanitizer- and UndefinedBehaviorSanitizer-clean.

It also checks that the declared byte range equals `product(shape) × dtype_size` whenever the dtype is one it names, so a corrupt header is caught rather than trusted.

## API

```c
st_status_t st_header_len(const uint8_t *buf, size_t len, uint64_t *out);
st_status_t st_locate(const uint8_t *buf, size_t len,
                      const char *name, size_t name_len, st_tensor *out);
st_status_t st_next(const uint8_t *buf, size_t len, size_t *cursor, st_tensor *out);
```

`st_locate` fills `st_tensor` with absolute `begin`/`end` offsets, dtype, up to eight dimensions and pointers into the original buffer. Keep that buffer alive. Set the enumeration cursor to zero before `st_next`. The header lists fifteen dtype spellings; an unlisted one reports `ST_DTYPE_UNKNOWN` and has no element-size check. Treat it as unsupported if size validation matters.

Names compare the raw bytes between JSON quotes. Escapes are bounded but not decoded. The caller must use the corresponding raw spelling. The scanner skips unknown fields; it does not establish unique names, nonoverlapping ranges or full JSON conformance. The measurement tool checks range tiling separately.

Statuses are `ST_OK`, `ST_NOT_FOUND`, `ST_ERR_ARG`, `ST_ERR_TRUNCATED`, `ST_ERR_HEADER`, `ST_ERR_MALFORMED`, `ST_ERR_BOUNDS` and `ST_ERR_RANK`. A nonzero enumeration cursor must be one returned by the previous successful call.

## Measured on a real checkpoint

`tools/measure_safetensors_locate.c` `mmap`s a file, enumerates every tensor, locates each again by name and checks the two agree, and checks the located ranges tile the tensor-data region with no gap and no overlap (which the format guarantees).

On `SmolLM2-135M-Instruct/model.safetensors` (a 269,060,552-byte file; no weights ship here, see `NOTICE`):

- **272 tensors** enumerated; **30,528** header bytes; **269,030,016** tensor-data bytes.
- The located ranges **cover exactly 269,030,016 bytes and tile the data region with no gap and no overlap**; `st_locate` by name agrees with the enumeration **for every tensor**.
- Every byte range and the tensor count agree, tensor for tensor, with an independent `json`-based parse of the same header.
- The old **≈ 74 ns per tensor** measurement timed repeated enumeration. It did not time named lookup. The tool now labels this quantity `enumeration rate`; named lookups are checked separately before timing.

An empty tensor list and one tensor of shape `[0]` both occupy zero data bytes. The first has no name to look up and no per-tensor rate. The second has one header entry to enumerate and compare by name. The measurement reports that difference even when byte coverage agrees.

## Verify

```bash
make standalone
make examples
make check-tools
```

Or directly:

```bash
cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude -o safetensors_locate_example examples/safetensors_locate_example.c && ./safetensors_locate_example
```

And on a checkpoint you already have:

```bash
cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude -o measure_safetensors_locate tools/measure_safetensors_locate.c
./measure_safetensors_locate model.safetensors [more shards ...]
```

## Edges

| Edge | Behaviour |
| :--- | :--- |
| **Name as a value** | A `"__metadata__"` (or other) string value equal to a tensor name is not matched; only `"name": {` is. |
| **Prefix names** | `"blk"` is not matched inside `"blk.weight"`; keys compare by exact length. |
| **Truncated / overrunning header** | Fewer than 8 bytes → `ST_ERR_TRUNCATED`; a header length past the buffer → `ST_ERR_HEADER`. |
| **Offsets past the data** | `data_offsets` beyond the tensor-data region → `ST_ERR_BOUNDS`; `begin > end` → `ST_ERR_BOUNDS`. |
| **Inconsistent range** | A byte span that is not `product(shape) × dtype_size` (for a named dtype) → `ST_ERR_MALFORMED`. |
| **Overflowing shape product** | Refused as malformed, rather than bypassing size validation. An actual zero extent makes the product zero even if another dimension is large. |
| **Missing or repeated required field** | Missing dtype, shape or offsets, or repeated required keys → `ST_ERR_MALFORMED`. |
| **More than eight dimensions** | `ST_ERR_RANK`; rank is never silently clipped. |
| **Malformed JSON** | An unterminated string, missing colon, or object cut off → `ST_ERR_MALFORMED`, with no read past the buffer. |
| **Absent name** | `ST_NOT_FOUND`. |

## Licence

Apache-2.0 (`LICENSE`).
