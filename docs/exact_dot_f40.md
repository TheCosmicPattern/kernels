# `exact_dot_f40.h` — an exact dot product of bfloat16 weights against float32 inputs

One C99 file. It includes `<stddef.h>` and `<stdint.h>` and nothing else, declares no floating-point variable, and contains no multiplication or division of values: every product is a shift, an addition or a table lookup.

[`examples/exact_dot_example.c`](../examples/exact_dot_example.c) exercises cancellation, the row-length limit, nonfinite weights and a rounding tie across nine exponent clusters. The input representation and conversion limits below are also part of the contract.

## What it computes

The sum of `W[j] × X[j]` over one row, where

- `W` is an array of **bfloat16 bit patterns** (`uint16_t`: 1 sign bit, 8 exponent bits, 7 mantissa bits), and
- `X` is an array of `exact_f40_t`, a sign, a 16-bit exponent and a 40-bit significand, which `exact_f40_from_f32_bits()` builds from the bits of a `float`.

The sum is formed in integers and rounded **once**, to nearest-even, to a 40-bit significand. Changing the column order preserves the result. Different sums can still round to the same value. For example, 1 and 1+2⁻⁸⁰ both round to 1. [Selecting the winning row](argmax_prescreen.md#what-do-the-missing-rows-tell-us) requires comparing the unrounded scores in that case.

It is **not** a general `double`-precision dot product. One operand is bfloat16, and the header uses that: a 7-bit mantissa makes each product one lookup in a 128-entry table built by repeated addition.

## Try it

```bash
make examples
```

or, by hand,

```bash
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o exact_dot_example examples/exact_dot_example.c && ./exact_dot_example
```

Selected output from the example follows. It also prints each of the twelve ways to order and bracket the three terms.

```text
scratch area: 1667072 bytes; longest row: 1536 columns
order 012   float32 sum  4.547474e-13   exact  4.547474e-13   stages 2
order 021   float32 sum  0.000000e+00   exact  4.547474e-13   stages 2
order 102   float32 sum  4.547474e-13   exact  4.547474e-13   stages 2
order 120   float32 sum  0.000000e+00   exact  4.547474e-13   stages 2
order 201   float32 sum  0.000000e+00   exact  4.547474e-13   stages 2
order 210   float32 sum  0.000000e+00   exact  4.547474e-13   stages 2
  ok      three terms, six orders: exact is 2^-41 in all six; float32 is not
  ok      1537-column row, unchecked call: the last column is dropped and the sum 1.0 comes back as 0
  ok      1537-column row, checked call: refused as too long, output untouched
  ok      bfloat16 NaN weight, checked call: refused as non-finite
  ok      bfloat16 infinity weight with a zero input: refused as non-finite
  ok      zero columns with valid arrays: success, output replaced with zero
  ok      float32 infinity and NaN bits are reported non-finite; 1.0 and the smallest subnormal are finite
nine exponent clusters: status 0, significand 0x8000000001, stages 0
  ok      nine exponent clusters: the last term breaks the tie in the wide sum
PASS  every line above holds.
```

The first block adds `1`, `-1` and `2^-41` in each of the six orders three terms can take. A `float` accumulator returns zero in four of them; the header returns `2^-41` in all six.

## Use it

Call the **checked** entry point. It does the same arithmetic as `exact_dot_bf16_f40()` and tells you when it cannot answer.

```c
#include "exact_dot_f40.h"

static exact_dot_scratch_t scratch;            /* about 1.6 MB: not on the stack */

int dot(const uint16_t *w_bf16, const uint32_t *x_f32_bits, size_t k,
        exact_f40_t *x_work /* k entries */, exact_f40_t *result) {
    if (k > EXACT_DOT_MAX_K) return -1;
    for (size_t j = 0; j < k; ++j) {
        if (!exact_f32_bits_is_finite(x_f32_bits[j])) return -1;
        x_work[j] = exact_f40_from_f32_bits(x_f32_bits[j]);
    }
    return exact_dot_bf16_f40_checked(w_bf16, x_work, k, &scratch, result, NULL)
           == EXACT_DOT_OK ? 0 : -1;
}
```

`exact_f40_to_f64_bits()` gives the result as the bits of a `double`. A 40-bit significand fits in a `double`'s 53, so that conversion loses nothing while the result is in a `double`'s normal range; the function has no overflow or subnormal path.

## The edges

**Can workers merge their local rounding states?** On this path the
leading bit is the 124th bit, counting the low bit as the first. At magnitude 2^100 the low unit is 2^−23.
Adding either 2^−30 or 2^−31 in the same sign leaves identical fields,
including the tail. The example checks both signs. Now add the two tiles
$(2^{100}+2^{-30})+(-2^{100}-2^{-31})$. The exact sum is $2^{-31}$.
Exchange the two small magnitudes and the exact sum becomes
$-2^{-31}$. Each worker still reports the same local fields in
both cases. A merge using only those fields must return the same answer.
This does not invalidate accumulation in the prescribed stage order.
The [binary32 merge example](../examples/tier_gemv_example.c) keeps the
full integer sum and count and checks both signs in both merge orders.

**How much information must a merge retain?** Fix the allowed future tiles and the required output rounding. Two partial sums may share a state only if every common continuation gives the same output. If every partial sum $x$ has a permitted cancelling tile $-x$ also usable after every other sum, and every nonzero attainable difference rounds to a nonzero value, then all distinct partial sums require distinct states. The continuation $-x$ gives zero after $x$ and a nonzero result after $y\ne x$. For $M$ such sums a fixed-length state therefore needs at least $\lceil\log_2 M\rceil$ bits. This lower bound depends on the actual continuation budget and output range. It does not charge a final rounded answer for a future merge that cannot occur. [Substitution in a later operation](https://github.com/TheCosmicPattern/TheCosmicPattern/blob/main/RESEARCH.md#which-identifications-survive-further-relating) gives the general criterion.

**The matching state count.** At a fixed stage with common allowable suffixes, form one row for each attainable partial sum, listing final rounded outputs for all those suffixes. If the stage and future tile schedule are known, the number of different rows is exactly the minimum number of states at this stage for deterministic sequential evaluation with unrestricted transition tables. Necessity is the distinguishing continuation argument above. For sufficiency, after tile $a$ keep the subrow indexed by suffixes beginning with $a$ and drop that prefix. Equal rows give equal successor rows. The empty suffix reads the result at termination. For history-dependent availability include a distinct unavailable marker if that distinction is required. This construction charges neither table storage nor a freely reassociable parallel merge. [Where occurrence reuse matters](https://github.com/TheCosmicPattern/relational-distinction/blob/main/NOTATION.md#where-a-carry-cancels).

A different finite FP32 design could keep the entire integer sum in
units of 2^−298. Each product has magnitude below 2^256. Even 2^21
products have scaled sum of magnitude strictly below 2^575, which fits
nine 64-bit limbs in two's complement. This bound concerns accumulated
value only. A layout of eighteen signed 64-bit bins with 32-bit chunks
uses 144 bytes and needs a bound on unpropagated contributions at every
merge. A bin with at most 2^31 chunks of magnitude at most 2^32−1
fits before carry propagation. Allow separately for incoming carries.
Neither layout replaces this header's scratch workspace or covers its
full F40 domain. The example measures the actual ABI size and allocates
the workspace statically.

These entry points expect valid arrays and normalized F40 inputs. The checked call validates row length, BF16 finiteness and stage completion. It does not validate arbitrary hand-built F40 exponents or the representability of an extreme result. Finite binary32 inputs and the documented nine-cluster example are the exercised input families. Independent full-range F40 review remains in [the open work](../OPEN_STATEMENTS.md).

| | unchecked `exact_dot_bf16_f40()` | checked `exact_dot_bf16_f40_checked()` |
| :--- | :--- | :--- |
| **A row longer than 1536 columns** | shortened to 1536 with nothing to say so: a row whose only non-zero term is column 1537 comes back as 0 | returns `EXACT_DOT_ERR_ROW_TOO_LONG` and leaves the output untouched |
| **A bfloat16 infinity or NaN among the weights** | read as an ordinary number with that exponent | returns `EXACT_DOT_ERR_NONFINITE` and preserves the previous result, including its sign |
| **Zero columns with valid arrays** | sum is zero | returns `EXACT_DOT_OK` and writes zero. Even an infinity in the backing array is outside the row. |
| **A float32 infinity or NaN among the inputs** | `exact_f40_from_f32_bits()` reads it as an ordinary number | the same; test the bits first with `exact_f32_bits_is_finite()` |
| **Scratch memory** | the caller supplies 1,667,072 bytes; the header allocates nothing | the same. Keep it static or on the heap, one per thread. |

### Wide-range cancellation and limb accumulation

The three products $1,\;\pm 2^{-126},\;-1$ sum exactly to their middle term.
With weights $(1,\pm 2^{-126},-2^{40})$ and inputs $(1,1,2^{-40})$, a naive
124-bit staged accumulator can lose the small product when the two units
cancel. The example checks both signs and all six column orders for every
exponent from −133 to −121.

The row's product exponents and length bound the number of bits needed by
either sign. If that bound exceeds the 124-bit accumulator, the routine
reuses the column-table storage to sum the original products in integer
limbs. It subtracts the sign totals before rounding. Wide rows and inputs
below the staged alignment range go directly to this calculation. Their
stage count is zero because they use no 40-place input splits.

Only nonzero products count toward this width. The example pads a two-column
sum, `1 + 2^-68`, to 1536 columns with zero products. Both rows round to
one in two stages. A zero product still occupies a column for the row-length
limit, and the checked call still rejects a nonfinite weight paired with zero.

On the compact path, each stage takes every input bit within 40 binary places of the largest exponent still outstanding. An integer bound can certify the final rounding before the last stage. It is conservative. In the padded example, even a change of either sign by `2^-68` would round back to one, yet the computation takes a second stage. The three-term cancellation example takes two stages and the 576-column example takes one.

In the nine-cluster example, the sum starts at the rounding midpoint `1 + 2^-40`, six pairs cancel, and the final `+2^-400` places the exact sum just above the midpoint. The wide path retains that term and rounds up to `1 + 2^-39` (printed significand `0x8000000001`, stage count `0`). The separate compact path enforces a 1640-stage limit, and the checked entry point returns `EXACT_DOT_ERR_NOT_CLOSED` if that limit is exhausted. Historical fixes are logged in [`ERRATA.md`](../ERRATA.md).

Inputs made from `float` values cannot reach nine such clusters by exponent range alone, but nothing in the type stops a caller building them, and the example does.

## What else is checked

`make verify` runs this header's suite in [`src/bf16wind.c`](../src/bf16wind.c) (`verify_exact_dot_suite`): the cancellation case, compared bit for bit with `2^-41`; a four-term sum in all 24 column orders; the row `+2^24, −2^24, +1, +1` in all 24 orders, exactly and with a float32 accumulator, whose results it prints; weights spanning 200 binary orders of magnitude, including a bfloat16 subnormal, compared with the exact value `2^-100 + 2^-133`; and a 576-column row reversed and shuffled. Its lines:

```text
  Env 2 (24/24 Permutations)   : 24/24 bit-identical (0.0 order drift)
  Env 2b (+2^24 -2^24 +1 +1)   : exact 2 in 24/24 orders; float32 gives 0 1 2, off by up to 2.0
  Env 4 (Input K=576 Row)      : stages = 1, reversed and shuffled bit-exact = YES, YES (73.0 us)
```

The front page's "FP32 drifts up to 2.0" comes directly from the `Env 2b` line above.

## Related work a reader will ask about

Compensated dot products (Ogita, Rump and Oishi, *Accurate sum and dot product*, SIAM J. Sci. Comput. 26, 2005) and long-accumulator methods solve the general double-precision problem. This header is narrower, as described above, and **no measurement against those methods is made in this repository**. If you run one, the result is welcome either way: see [`OUTSIDE_REPORTS.md`](../OUTSIDE_REPORTS.md).

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
