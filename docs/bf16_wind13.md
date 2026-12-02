# `bf16_wind13.h` — bfloat16 weight rows at 13 bits each, lossless, with every row at a known offset

One C99 file. It includes `<stddef.h>` and `<stdint.h>` and nothing else, and calls nothing from libc.

This page is for someone deciding whether to store weights this way, or to read a file that does. It says what the header does, shows the smallest program that uses it, and lists what the code does at its edges. Everything it says about the header's behaviour at its edges is a line printed by the example below, which exits non-zero if any line stops holding.

## What it does

A bfloat16 weight is 16 bits: 1 sign, 8 exponent, 7 mantissa. Within one row of a trained matrix the exponents usually sit in a narrow band. If a row's exponents span at most 32 consecutive values, the header stores the lowest one once, in a byte, and then each weight in 13 bits: the sign, a 5-bit offset from that lowest exponent, and the 7 mantissa bits unchanged.

- **Lossless.** Unpacking returns the original 16 bits of every weight.
- **Fixed size per row.** A row of `K` weights is `1 + ceil(13K / 8)` bytes whatever its contents, so row `r` starts at `r` times that. A reader can map the file and jump to any row without decoding the rows before it. General-purpose compressors give that up.
- **3 bits saved per weight**, less one byte per row: 18.7% smaller for a 576-column row.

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
row of 576 weights: 1152 bytes raw, 937 bytes packed (13.0139 bits per weight)
row 2 read at byte offset 1874 without reading rows 0 and 1: every bit identical
row with one exact zero: exponent span 127, packer returned 1 (span overflow), output untouched
buffers one byte short: refused by pack and by unpack
a row of infinities and NaNs, and a row of zeros and subnormals: each read back bit for bit
PASS  packed rows read back bit for bit; an unpackable row is refused whole.
```

## Use it

```c
#include "bf16_wind13.h"

size_t stride = bf16_wind13_row_bytes(K);               /* bytes per packed row */

if (bf16_wind13_pack_row(row, K, dst, stride, NULL) != BF16_WIND13_OK) {
    /* this row does not fit the format: store it another way */
}
bf16_wind13_unpack_row(file + r * stride, stride, K, out);   /* row r, directly */
```

`bf16_wind13_measure_row()` reports a row's lowest and highest exponent and whether it fits, without packing it.

## What to know before relying on it

Each row is a line of the run above, except the last two, which are how the bytes are laid out and what the source contains.

| | what the header does | what that asks of the caller |
| :--- | :--- | :--- |
| **A row that does not fit** | If a row's exponents span more than 31, `bf16_wind13_pack_row()` returns `BF16_WIND13_ERR_SPAN_OVERFLOW` **and writes nothing**. It never truncates a weight to make it fit. | Check the return value. The header has no second encoding for such a row. The companion proposal's answer is to leave any tensor that has one in its original form. |
| **An exact zero** | `+0` and `-0` have exponent field 0. A row that holds one beside ordinary weights therefore spans far more than 31 and **is refused**, as the example shows. A row that is zero throughout fits. | Expect this for pruned or masked matrices. Measure before choosing the format. |
| **Subnormals, infinities, NaN** | No special case. Each is a sign, an exponent field and a mantissa like any other weight, and counts toward the row's span. | Nothing, beyond the row fitting. |
| **Buffer sizes** | Packing and unpacking both return `BF16_WIND13_ERR_BUF_TOO_SMALL` if the buffer is shorter than `bf16_wind13_row_bytes(K)`. | Size buffers with that function. |
| **Byte order** | The 13-bit fields are written as a little-endian bit stream, one byte at a time. | Nothing: the bytes are the same on any host. |
| **Compiler** | Under GCC and Clang, `bf16_wind13_row_bytes()` contains an empty inline-assembly statement that stops the optimiser turning its shifts back into a multiply. Other compilers skip it. | Nothing, unless your build forbids inline assembly. |

The header also contains `bf16_wind13_accum_csa64()`, which adds a packed row into a 1,024-byte carry-save plane without unpacking it. It expects a per-column lookup table that the caller builds, in the layout [`exact_dot_f40.h`](exact_dot_f40.md) builds in its own scratch area (`col_lut`, filled by `exact_col_build()`). Nothing in this repository calls `bf16_wind13_accum_csa64()`, and no check here exercises it, so treat it as unverified.

## What is checked

`make verify` runs this header's suite in [`src/bf16wind.c`](../src/bf16wind.c) (`verify_wind13_suite`): every row of the matrix it is given is measured, packed and unpacked, and the bit errors and the widest span are reported (a row that does not fit stops the suite with an error, rather than being counted); a four-weight row spanning 200 exponents must be refused; and the pack-and-unpack speed is timed. With no model file present it says so on its first line and runs on generated data.

The figures on the front page — bits per weight, rows that did not fit, and the comparison with `zlib` and `lzma` — are for the model files named there. They are a measurement of those files, not a property of the format: a matrix with exact zeros scattered through it would show many rows that do not fit.

## Where this is meant to go

[`docs/RFC_ROW_MMAP.md`](RFC_ROW_MMAP.md) proposes a companion file layout built on this header, beside the existing tensor format and with no change to it. The package that proposal describes does not exist yet; this header and the `bf16wind` program in `src/` are what there is to run.

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
