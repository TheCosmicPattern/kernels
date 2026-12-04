# `tier_gemv.h` — Interval-Certified Exponent-Tier Matrix-Vector Product

One C99 header (`<stddef.h>` and `<stdint.h>` only), with zero floating-point operations and zero dynamic allocation. Evaluates a `bfloat16 × float32` matrix-vector product `W x` across descending exponent tiers (`t = E_w + E_x`) inside a 640-bit signed two's-complement integer accumulator, pruning hopeless rows and stopping early as soon as exact integer bounds prove the top-1 row cannot change.

## Why tiers and intervals, and what broke without them

Every `bfloat16` weight `w` (`7`-bit mantissa) and `float32` activation `x` (`23`-bit mantissa) decomposes exactly into:

```text
w = s_w · 2^(E_w − 134),   |s_w| ≤ 255
x = s_x · 2^(E_x − 150),   |s_x| < 2²⁴
w · x = (s_w · s_x) · 2^(E_w + E_x − 284)
```

Grouping terms by exponent sum `t = E_w + E_x ∈ [2 .. 508]` allows the largest terms to be accumulated first. Unlike earlier tier heuristics that stopped after a fixed tier budget or checked float intervals without rigorous bounds:

1. **Multiply-on-demand:** Pass 0 reads exponents only (`0` integer products) to index active tiers and per-row non-zero counts. Multiplications `s_w · s_x` run **only** on cells inside evaluated coarse tiers of surviving candidate rows. Finer tiers below the stopping point never perform a single product.
2. **Zero-float 640-bit accumulation:** Because `254 + 254 − 2 + 32 = 540` bits covers the entire finite IEEE-754 `bfloat16 × float32` exponent span, a 10-limb (`640`-bit) signed two's-complement accumulator retains every subnormal and cancellation term without overflow or rounding error.
3. **Near-tie safety:** Suppose row 0 holds `[1.0078125, 0]` (`0x3F81, 0x0000`) and row 1 holds `[1.0, 0.015625]` (`0x3F80, 0x3C80`) against `x = [1.0, 1.0]`. Evaluating tier 254 alone yields `1.0078125 > 1.0`, so a naive 1-tier early exit picks row 0 wrongly. Because row 1 retains one unsummed cell at `rem_tmax = 248`, `tier_gemv.h` computes `r1_hi > r0_lo`, marks the boundary ambiguous, descends to tier 248, and certifies row 1 (`1.015625`).

## Verify

```bash
make standalone
make examples
```

Or compile and run [`examples/tier_gemv_example.c`](../examples/tier_gemv_example.c) directly:

```bash
cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude -o tier_gemv_example examples/tier_gemv_example.c && ./tier_gemv_example
```

Also measure against real checkpoints (`lm_head.weight`, `down_proj`, etc.):

```bash
cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude -o measure_tier_gemv tools/measure_tier_gemv.c
./measure_tier_gemv model.safetensors hidden.f32
```

## Edges

| Edge | Behaviour |
| :--- | :--- |
| **Near-tie ambiguity** | Interval overlap prevents early exit; descends until exact margin separates or tiers exhaust. |
| **Exact ties** | Exhausts all active tiers on tied rows, selects the lowest tied row index, sets `exact_tie = 1` and `tie_count`. |
| **Subnormals & cancellation** | Exact bit-identical agreement with `exact_dot_f40_to_f64_bits()` across `2^-133` + `±1.0` cancellation. |
| **Non-finite inputs** | Any `bfloat16` or `float32` Inf / NaN returns `TG_ERR_NONFINITE`. |

## Licence

Apache-2.0 (`LICENSE`).
