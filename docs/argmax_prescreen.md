# `argmax_prescreen.h` — the largest row of `W x` from about half the products, with nothing left to chance

One C99 file with `<stddef.h>` and `<stdint.h>` only. It calls nothing from libc or libm. Unlike the other headers here it uses double-precision arithmetic, and it carries the rounding error of every step into its bounds.

Everything this page says about the header's behaviour is a line printed by [`examples/argmax_prescreen_example.c`](../examples/argmax_prescreen_example.c), which `make examples` builds and runs and which exits non-zero if any line stops holding; the model figures are printed by [`tools/measure_argmax.c`](../tools/measure_argmax.c).

## What it does

A language model's last step multiplies its hidden state `x` by a `V × d` matrix `W`, one row per vocabulary entry, and greedy decoding keeps only the row with the largest score. For row `v`, once the columns `S` have been read and `R` are left,

```text
W_v · x  =  W_v,S · x_S  +  m_R · x_R  +  (W_v,R − m_R) · x_R
         ≤  p_v  +  c  +  ‖W_v,R − m_R‖ ‖x_R‖           (Cauchy–Schwarz, for any vector m)
```

With `m` the column mean of `W`, shared structure can make the final norm small. Reading the largest `|x|` first reduces `‖x_R‖`. A row is excluded only when its upper bound falls strictly below a lower bound for a full score. The example reads 44% of the columns, extends survivors to 67%, then bounds the rest of each remaining row.

**When is the winner known?** With one survivor, every other row has already been excluded. With several, compare the unrounded sums in [`tier_gemv.h`](tier_gemv.md). Consider rows (1,0,0) and (1,1,0) against (1,2⁻⁸⁰,0). Row 1 wins. Returning a 40-bit significand for each dot turns both scores into 1. Widening those rounded values to double still selects row 0 under a lowest-index tie rule. Even a comparison against every row missed this error because both scans rounded. The example checks the known winner directly, reverses the order, changes the sign and includes a genuine tie.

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

The example needs no model file. Its output includes

```text
  ok      signed gaps of 2^-80, exact ties and the deciding column 1537
  ok      a 4096 x 256 matrix prepared
300 inputs: the rows kept and settled exactly give the exact argmax over all 4096 rows 300 times
  rows kept on average: 140 after stage 1, 2 after stage 2, 1 after stage 3 (at most 1), sole survivors need no extra dot; products of a weight and an input: 45.00% of the full product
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

`SmolLM2-135M-Instruct` shares its output matrix with its token embedding. [hidden_states.py](../tools/hidden_states.py) uses NumPy to produce the final hidden states for token IDs 1000 through 1255. The original December 2 check compared rounded scores. In the December 17 replay, every input had one survivor. An exhaustive scan of the unrounded scores checked all 256 answers. The product counts exclude that verification scan.

```sh
python3 tools/hidden_states.py "$MODEL_DIR" hidden.f32
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o measure_argmax tools/measure_argmax.c
./measure_argmax "$MODEL_DIR/model.safetensors" hidden.f32
```

```text
matrix 49152 x 576, 256 inputs, k1 = 253, k2 = 386
rows kept: 18298.5 after stage 1, 281.14 after stage 2, 1.000 after stage 3 on average (at most 1), sole survivors need no extra dot
products of a weight and an input, screen and exact settlement together: 52.71% of the full product (47.29% skipped)
answers equal to the exact argmax over all 49152 rows: 256 of 256
```

Other stage widths were tried on the same inputs (`k1, k2` = 120/300, 160/330, 200/300, 200/360, 230/400, 280/420, 320/450): each skipped between 41.2% and 46.9%, so the defaults stand. The research code reported `48.98%` to `51.26%` on hidden states from natural text; these inputs are a fixed run of token ids, chosen so that no tokenizer is needed, and the two figures are not of the same inputs.

## Use it

```c
#include "argmax_prescreen.h"
#include "tier_gemv.h"
#include <string.h>

apre_table_t T;
if (apre_prepare(&T, W, V, d, mean, cnorm2, wnorm) != APRE_OK) return 1;

size_t n, winner;
if (apre_screen(&T, x, k1, k2, xd, ord, p, rem, cand, &n, &stats) != APRE_OK) return 1;
if (n == 1) winner = cand[0];
else {
    /* bits is caller-provided scratch for d uint32_t values. */
    memcpy(bits, x, d * sizeof(*bits));
    if (tier_gemv_best_row_bits(W, V, d, bits, cand, n, &winner) != TG_OK) return 1;
}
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
