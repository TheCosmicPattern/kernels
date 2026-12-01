# `exact_dot_f40.h` — an exact dot product of bfloat16 weights against float32 inputs

One C99 file. It includes `<stddef.h>` and `<stdint.h>` and nothing else, declares no floating-point variable, and contains no multiplication or division of values: every product is a shift, an addition or a table lookup.

This page is for someone deciding whether to drop that one file into their own project. It says what the header computes, shows the smallest program that uses it, and lists what the code does at its edges. Every limit below was read from the header itself.

## What it computes

The sum of `W[j] × X[j]` over one row, where

- `W` is an array of **bfloat16 bit patterns** (`uint16_t`: 1 sign bit, 8 exponent bits, 7 mantissa bits), and
- `X` is an array of `exact_f40_t`, a sign, a 16-bit exponent and a 40-bit significand, which `exact_f40_from_f32_bits()` builds from the bits of a `float`.

The sum is formed exactly, in integers, and rounded **once**, to nearest-even, to a 40-bit significand. Because nothing is rounded before the end, the result does not depend on the order of the columns.

It is **not** a general `double`-precision dot product. One operand is bfloat16, and the header uses that: a 7-bit mantissa makes each product one lookup in a 128-entry table built by repeated addition.

## Try it

```bash
make examples
```

or, by hand,

```bash
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o exact_dot_example examples/exact_dot_example.c && ./exact_dot_example
```

[`examples/exact_dot_example.c`](../examples/exact_dot_example.c) adds the three terms `1`, `-1` and `2^-41` in all six orders. It prints:

```text
scratch area: 1667072 bytes; longest row: 1536 columns
order 012   float32 sum  4.547474e-13   exact  4.547474e-13   stages 2
order 021   float32 sum  0.000000e+00   exact  4.547474e-13   stages 2
order 102   float32 sum  4.547474e-13   exact  4.547474e-13   stages 2
order 120   float32 sum  0.000000e+00   exact  4.547474e-13   stages 2
order 201   float32 sum  0.000000e+00   exact  4.547474e-13   stages 2
order 210   float32 sum  0.000000e+00   exact  4.547474e-13   stages 2
PASS  the exact result is 2^-41 in every order; float32 is not.
```

A `float` accumulator returns zero in four of the six orders. The header returns `2^-41` in all six. The program exits non-zero if that stops being true.

## Use it

```c
#include "exact_dot_f40.h"

static exact_dot_scratch_t scratch;            /* about 1.6 MB: not on the stack */

exact_f40_t dot(const uint16_t *w_bf16, const uint32_t *x_f32_bits, size_t k,
                exact_f40_t *x_work /* k entries */) {
    for (size_t j = 0; j < k; ++j)
        x_work[j] = exact_f40_from_f32_bits(x_f32_bits[j]);
    return exact_dot_bf16_f40(w_bf16, x_work, k, &scratch, NULL);
}
```

`exact_f40_to_f64_bits()` gives the result as the bits of a `double`. A 40-bit significand fits in a `double`'s 53, so that conversion loses nothing.

## What to know before relying on it

Read from the code, not from a specification.

| | what the header does | what that asks of the caller |
| :--- | :--- | :--- |
| **Row length** | A row longer than `EXACT_DOT_MAX_K` (1536) is **silently shortened** to 1536 columns. No error is returned. | Check the length yourself, or split the row. |
| **Scratch memory** | The caller supplies an `exact_dot_scratch_t` of 1,667,072 bytes. The header allocates nothing. | Keep it static or on the heap, and give each thread its own. |
| **Special values** | There is no branch for infinity or NaN in either operand. Such a bit pattern is read as an ordinary number with that exponent. | Screen the inputs first. |
| **Stages** | The exact sum is consumed in stages of 40 bits of input exponent, at most `EXACT_DOT_MAX_STAGES` (8). An integer test ends the loop early once nothing left can change the rounded result; the last argument reports how many stages ran. | If it reports 8, the inputs spanned more exponent range than the loop consumes. |
| **Converting out** | `exact_f40_to_f64_bits()` assumes the result is in the normal range of a `double`. It has no overflow or subnormal path. | Check the exponent if the result may be extreme. |
| **Zero** | `+0` and `-0` weights contribute nothing; an all-zero row returns zero with zero stages. | Nothing. |

## What is checked

`make verify` runs this header's suite in [`src/bf16wind.c`](../src/bf16wind.c) (`verify_exact_dot_suite`). It has four parts:

1. the cancellation case above, compared bit for bit with `2^-41`;
2. a four-term sum in all 24 column orders, each compared bit for bit with the first;
3. weights spanning 200 binary orders of magnitude, including a bfloat16 subnormal, compared with the exact value `2^-100 + 2^-133`;
4. a 576-column row under a random column shuffle.

The widest exponent span among those checks is 200. A row that would need all eight stages is not among them.

## Related work a reader will ask about

Compensated dot products (Ogita, Rump and Oishi, *Accurate sum and dot product*, SIAM J. Sci. Comput. 26, 2005) and long-accumulator methods solve the general double-precision problem. This header is narrower, as described above, and **no measurement against those methods is made in this repository**. If you run one, the result is welcome either way: see [`OUTSIDE_REPORTS.md`](../OUTSIDE_REPORTS.md).

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
