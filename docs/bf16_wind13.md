# `bf16_wind13.h` — bfloat16 weight rows at 13 bits each, lossless, with every row at a known offset

One C99 file. It includes `<stddef.h>` and `<stdint.h>` and nothing else, and calls nothing from libc.

Use this representation for equal-length rows that all fit the exponent window when you need direct access. The example checks all 65,536 BF16 bit patterns in eight windows. It compares each packed bit with the specified layout before decoding, so a packer and decoder that agree on the wrong layout fail. Separate cases exercise refused rows, buffer limits and the accumulator.

## What it does

A bfloat16 weight is 16 bits: 1 sign, 8 exponent, 7 mantissa. Within one row of a trained matrix the exponents usually sit in a narrow band. If a row's exponents span at most 32 consecutive values, the header stores the lowest one once, in a byte, and then each weight in 13 bits: the sign, a 5-bit offset from that lowest exponent, and the 7 mantissa bits unchanged.

- **Lossless.** Unpacking returns the original 16 bits of every weight.
- **Fixed size per row.** A row of `K` weights takes `1 + ceil(13K / 8)` bytes, so row `r` starts at `r` times that. No preceding row needs decoding. Indexed compressed blocks offer another access trade-off; this repository's zlib and lzma comparison uses unindexed streams.
- **Stored size.** The row uses one header byte and rounds its 13-bit payload up to a whole byte. For 576 weights this is 937 bytes versus 1,152 raw, a saving of 18.7%. For three weights both forms take six bytes.

## Try it

```bash
make examples
```

or, by hand,

```bash
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o bf16_wind13_example examples/bf16_wind13_example.c && ./bf16_wind13_example
```

[`examples/bf16_wind13_example.c`](../examples/bf16_wind13_example.c) needs no model file. It prints:

```text
All 65,536 BF16 bit patterns match the wire layout and decode exactly.
Identical negative bucket arrays: the base bytes distinguish 1 - 1 from 1 - 2.
row sizes from 0 through 4095 agree; unrepresentable size refused: yes
row of 576 weights: 1152 bytes raw, 937 bytes packed (13.0139 bits per weight)
row 2 read at byte offset 1874 without reading rows 0 and 1: every bit identical
row with one exact zero: exponent span 127, packer returned 1 (span overflow), output untouched
buffers one byte short: refused by pack and by unpack
a row of infinities and NaNs, and a row of zeros and subnormals: each read back bit for bit
signed zeros beside a normal: exponent 31 round-trips, exponent 32 is refused before writing
the 1 KiB accumulator: 65 of 65 rows (the last of zeros, subnormals and small normals) give all 64 bucket sums exactly
  reading exponent field 0 with an implicit leading one would change that last row's sums: it would
PASS  packed rows read back bit for bit; an unpackable row is refused whole.
```

## Use it

```c
#include "bf16_wind13.h"

int main(void) {
    const uint16_t row[] = {0x3f80, 0xbf80, 0x4000}; /* 1, -1, 2 */
    uint8_t packed[6]; /* one header byte and 39 payload bits */
    uint16_t restored[3];
    size_t written;
    if (bf16_wind13_pack_row(row, 3, packed, sizeof packed, &written) != BF16_WIND13_OK)
        return 1;
    if (bf16_wind13_unpack_row(packed, written, 3, restored) != BF16_WIND13_OK)
        return 1;
    for (size_t i = 0; i < 3; ++i)
        if (restored[i] != row[i]) return 1;
    return 0;
}
```

`bf16_wind13_measure_row()` reports the lowest and highest exponent of a supplied row. An empty row fits. With a null input pointer and positive width the function returns `applicable = 0` and leaves the range fields at zero. A supplied row of signed zeros has measured span zero and fits.

Once all equal-width rows are packed, row `r` begins at byte `r * bf16_wind13_row_bytes(K)`. For a third-row read, see [the multi-row example](../examples/bf16_wind13_example.c). If a row is refused, the caller must keep its original words or record an alternative representation before relying on that layout.

## What to know before relying on it

Offset 31 with mantissa zero already means an ordinary power of two
when the base is 100. Both signs round-trip in the example. A sparse
variant reserving these words for signed zeros must identify its format
out of band, limit nonzero spans to 30 or escape collisions, and specify
the all-zero row and the treatment of subnormals. Keep the row stride
and random-access contract explicit. For eight weights the payload is
13 bytes. A shuffle mask applied after a 16-byte load cannot authorize
reading three bytes past a row. Copy only available bytes into a padded
local vector or use a bounded load, including for the final partial group.

The caller supplies valid arrays and checks the returned status before using output.

| | what the header does | what that asks of the caller |
| :--- | :--- | :--- |
| **A row that does not fit** | If a row's exponents span more than 31, `bf16_wind13_pack_row()` returns `BF16_WIND13_ERR_SPAN_OVERFLOW` **and writes nothing**. It never truncates a weight to make it fit. | Check the return value. The header has no second encoding for such a row. The companion proposal's answer is to leave any tensor that has one in its original form. |
| **An exact zero** | Both signed zeros have exponent field 0. A nonempty row containing either one fits exactly when its largest exponent field is at most 31. The example changes that field from 31 to 32 with the same signed zeros. | Measure masked and pruned rows too. For an accepted row both zero signs survive unpacking. |
| **Subnormals, infinities, NaNs** | Packing and unpacking preserve the exact bits when the row fits, including a NaN's payload. | The accumulator uses a finite-weight lookup table. Bitwise round-trip of a NaN or infinity establishes storage fidelity only. |
| **Buffer sizes** | Packing and unpacking both return `BF16_WIND13_ERR_BUF_TOO_SMALL` if the buffer is shorter than `bf16_wind13_row_bytes(K)`. | Size buffers with that function. |
| **Size overflow** | `bf16_wind13_row_bytes(K)` returns zero if the exact stride is unrepresentable. Packing, unpacking and accumulation refuse unrepresentable array sizes. | Check for zero before allocating or multiplying by a row count. |
| **Byte order** | The 13-bit fields are written as a little-endian bit stream, one byte at a time. | Nothing: the bytes are the same on any host. |
| **Compiler** | The source uses standard C99 arithmetic. A compiler may choose multiplication instructions when lowering it. | Inspect generated code if instruction selection matters to your target. |

The header also contains `bf16_wind13_accum_csa64()`, which adds a packed row into a 1,024-byte carry-save plane (32 relative exponents × 2 sign faces × 2 words) without unpacking it. It expects a per-column lookup table that the caller builds, in the layout [`exact_dot_f40.h`](exact_dot_f40.md) builds in its own scratch area (`col_lut`, filled by `exact_col_build()`). The example checks every one of its 64 bucket sums against a sum formed independently, on 64 ordinary rows and one of zeros, subnormals and small normals. That check found, on 2026-12-02, that the function read exponent field 0 with an implicit leading one, so an exact zero added `128·q` and a subnormal `(128 + m)·q`; it now reads them as the exact dot product does (nothing, and `2m·q`). The example also shows the old reading would change that row's sums.

**Combining rows.** With unit activation, the one-weight rows `−1` and `−2` produce identical 1 KiB arrays. Both have coefficient 128 at negative offset zero. Their base exponent fields are 127 and 128. Beside the row for `+1`, the first cancels exactly and the second leaves `−1`. At a common activation scale, combine coefficients with the same sign and the same **base plus offset**. A shared 32-slot plane can hold all occupied exponent fields directly when the highest and lowest differ by at most 31. The standalone example checks the two sums from the packed rows.

Bucket sums use unsigned 64-bit arithmetic. For an ordinary integer sum the combined coefficient must fit. The example's 20-bit column values ensure that bound for its individual rows. The 1 KiB counts only the bucket plane; the per-column lookup table is additional memory.

## What is checked

`bf16wind inspect` reads **every** 2D bfloat16 tensor of one or more `.safetensors` files whole, measures each row's span, packs and unpacks each row that fits, and prints the totals and the count of rows at each span. On `SmolLM2-135M-Instruct` (2026-12-02, under a second):

```text
2D bfloat16 tensors : 211
rows                : 204672, of 134479872 weights
rows over span 31   : 0 (counted at their raw size: the format does not hold them)
widest row span     : 28
bytes raw / packed  : 268959744 / 218734464 (13.0122 bits per weight)
bit errors          : 0 after pack and unpack of every row that fits
row spans           : 7:43 8:1610 9:12997 10:34745 11:47373 12:42151 13:28742 14:17438 15:9439 16:5027 17:2518 18:1302 19:613 20:329 21:179 22:82 23:37 24:26 25:10 26:6 27:2 28:3
```

On `Qwen3-0.6B` 4-bit, whose bfloat16 tensors are the quantization scales and biases: 394 tensors, 992,000 rows, widest span 5, 0 bit errors, 13.43 bits per weight (its rows are short, so the byte per row weighs more). `DeepSeek-V2-Lite-Chat` 4-bit stores its scales in float16, so the header does not apply to it and `inspect` finds no bfloat16 tensor.

`make verify` exercises generated rows. With `./bf16wind verify model.safetensors`, it reads up to 256 actual rows of `lm_head.weight`, or the tied `model.embed_tokens.weight` if the head is absent. Their declared width is retained. An explicitly supplied invalid file is refused. Every selected row is measured, packed and unpacked; a row that does not fit stops this suite. A separate four-weight row spanning 200 exponents must be refused.

[`tools/compare_compressors.py`](../tools/compare_compressors.py) compares all selected 2D bfloat16 tensors across the supplied shards. If a selected tensor declares bytes that cannot be read, the command names it and exits before printing any aggregate. Otherwise the winding, `zlib -9` and `lzma` measurements cover the same bytes. On `SmolLM2-135M-Instruct` (2026-12-02), the sizes were `13.0122`, `12.7084` and `11.3380` bits per weight. The two compressed streams are smaller and have no row index in this experiment. A matrix with scattered exact zeros can have many rows that do not fit the winding.

For three rows of eight weights, `bf16wind pack` writes 42 bytes when every row fits. The third row starts at byte 28. If the middle row exceeds the window, `pack` reports row 1 (counting from zero) and preserves the destination. On the corresponding tensor, `inspect` and the compressor comparison count 14 + 16 + 14 = 44 bytes of estimated payload. Byte 30 would be the start of the third row in a mixed layout storing those payloads consecutively. Such a format would also need to identify the raw row. Run `make check-tools` to exercise both inputs.

## Where this is meant to go

[`docs/RFC_ROW_MMAP.md`](RFC_ROW_MMAP.md) proposes a companion file layout built on this header, beside the existing tensor format and with no change to it. The package that proposal describes does not exist yet; this header and the `bf16wind` program in `src/` are what there is to run.

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
