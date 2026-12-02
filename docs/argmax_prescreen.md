# `argmax_prescreen.h` — the largest row of `W x` from about half the products, with nothing left to chance

One C99 file with `<stddef.h>` and `<stdint.h>` only. It calls nothing from libc or libm. Unlike the other headers here it uses double-precision arithmetic, and it carries the rounding error of every step into its bounds.

Everything this page says about the header's behaviour is a line printed by [`examples/argmax_prescreen_example.c`](../examples/argmax_prescreen_example.c), which `make examples` builds and runs and which exits non-zero if any line stops holding; the model figures are printed by [`tools/measure_argmax.c`](../tools/measure_argmax.c).

## What it does

A language model's last step multiplies its hidden state `x` by a `V × d` matrix `W`, one row per vocabulary entry, and greedy decoding keeps only the row with the largest score. For row `v`, once the columns `S` have been read and `R` are left,

```text
W_v · x  =  W_v,S · x_S  +  m_R · x_R  +  (W_v,R − m_R) · x_R
         ≤  p_v  +  c  +  ‖W_v,R − m_R‖ ‖x_R‖           (Cauchy–Schwarz, for any vector m)
```

With `m` the column mean of `W` the last norm is small, because the rows of an embedding share a large common part; reading the columns where `|x|` is largest first makes `‖x_R‖` small. A row whose bound falls below a lower bound of some row's full score cannot be the largest, and is dropped. The header does this in three stages: 44% of the columns for every row, 67% for the rows left, then the rest of each remaining row as an interval. The rows that survive are settled exactly by the caller with [`exact_dot_f40.h`](exact_dot_f40.md).

**Why the bounds are rigorous.** A product of a bfloat16 weight (8 significant bits) and a float32 input (24) is exact in a double. Each sum of `n` terms is within `(n + 8)·2⁻⁵³` of its exact value times the sum of the terms' sizes, and those sizes are bounded by the row and input norms, which are computed and rounded up. The square root is Newton's method, whose every step after the first is at or above the true root, rounded up once more. Every bound carries these terms, so the true argmax is never dropped.

**Where it comes from.** The same cascade was measured in the author's research code, with float32 bounds and a fixed slack of `1e-5`. That slack is not a certificate: the last part of the run below builds scores near `2e3`, where float32 rounding is ten times the slack, and the research rule drops the winning row in 14 of 40 inputs. This header keeps it in all 40.

## Try it

```bash
make examples
```

or, by hand,

```bash
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o argmax_prescreen_example examples/argmax_prescreen_example.c && ./argmax_prescreen_example
```

It needs no model file, and takes about half a minute, most of it settling all 4,096 rows exactly to check every answer. It prints:

```text
  ok      a 4096 x 256 matrix prepared
300 inputs: the rows kept and settled exactly give the exact argmax over all 4096 rows 300 times
  rows kept on average: 140 after stage 1, 2 after stage 2, 1 after stage 3 (at most 1), each then settled exactly; products of a weight and an input: 45.02% of the full product
  ok      the exact argmax is among the rows kept, every time, and settling them finds it
  ok      and finding it took under half the products of the full matrix-vector product
  ok      three rows with exactly the same score are all kept; the caller chooses among equals
  ok      an input that is zero in a third of its places: still the exact argmax
  ok      a float32 infinity in the input is refused
40 inputs with scores near 2e3: this header kept the exact winner 40 times; the float32 rule with slack 1e-5 dropped it 14 times
  ok      with rigorous bounds the winner is never dropped
  ok      with float32 bounds and a fixed slack it is: the slack is not a certificate
PASS  every line above holds.
```

## On a real model

`SmolLM2-135M-Instruct` ties its output matrix to its token embedding: `49,152 × 576` bfloat16. [`tools/hidden_states.py`](../tools/hidden_states.py) (the one file here that needs numpy) runs the model on the token ids 1000 to 1255 and writes the 256 final hidden states; `tools/measure_argmax.c` screens each, settles what survives exactly, and settles all 49,152 rows exactly to check the answer. On 2026-12-02:

```text
matrix 49152 x 576, 256 inputs, k1 = 253, k2 = 386
rows kept: 18298.5 after stage 1, 281.14 after stage 2, 1.000 after stage 3 on average (at most 1), each settled exactly
products of a weight and an input, screen and exact settlement together: 52.71% of the full product (47.29% skipped)
```

The same run with the check against every row (about fifteen minutes, almost all of it settling 49,152 rows exactly 256 times) ends:

```text
answers equal to the exact argmax over all 49152 rows: 256 of 256
```

Other stage widths were tried on the same inputs (`k1, k2` = 120/300, 160/330, 200/300, 200/360, 230/400, 280/420, 320/450): each skipped between 41.2% and 46.9%, so the defaults stand. The research code reported `48.98%` to `51.26%` on hidden states from natural text; these inputs are a fixed run of token ids, chosen so that no tokenizer is needed, and the two figures are not of the same inputs.

## Use it

```c
#include "argmax_prescreen.h"
#include "exact_dot_f40.h"

apre_table_t T;
apre_prepare(&T, W, V, d, mean, cnorm2, wnorm);     /* once per matrix; arrays are yours */

size_t n;
apre_screen(&T, x, k1, k2, xd, ord, p, rem, cand, &n, &stats);
/* cand[0..n) can still be the argmax; settle each with exact_dot_bf16_f40() and take the largest */
```

## The edges

Each row is a line of the run above.

| | what happens | what that asks of the caller |
| :--- | :--- | :--- |
| **Exact ties** | Rows with exactly the same score are all kept. | Choose among equals by your own rule (the example takes the lowest index). |
| **Zeros in the input** | Handled like any value; the answer is still the exact argmax. | Nothing. |
| **Infinities and NaN** | A float32 one in the input, or a bfloat16 one in the matrix, is refused with `APRE_ERR_NONFINITE`. | Screen non-finite values out first. |
| **How much it saves** | Depends on the matrix and the inputs: 55% on the example's embedding-shaped matrix, 47% on `SmolLM2-135M-Instruct` with the inputs above. A matrix whose rows share no common part gains little. | Measure on your own model with `tools/measure_argmax.c`. |
| **Memory** | The caller supplies `d + 2V` doubles once, and `2d + 2V` scratch values per input. | Allocate once and reuse. |

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
