# Exact scores and early winners with `tier_gemv.h`

One C99 header (`<stddef.h>` and `<stdint.h>` only), with zero floating-point operations and zero dynamic allocation. Evaluates a `bfloat16 × float32` matrix-vector product `W x` across descending exponent tiers (`t = E_w + E_x`) inside a 640-bit signed two's-complement integer accumulator, pruning hopeless rows and stopping early as soon as exact integer bounds prove the top-1 row cannot change.

## Split a dot product across workers

For finite BF16 weights and binary32 inputs, split a row anywhere. Each worker keeps ten 64-bit words and a count. Merge in any tree, then round once. In [the example](../examples/tier_gemv_example.c), the largest positive and negative finite products cancel across chunks. **All six merge orders retain the smallest product, $2^{-282}$**, in an 8,192-column row.

```c
tg_dot_t a = {0}, b = {0};
if (tg_dot_append_bits(&a, w, x, split) != TG_OK) return 1;
if (tg_dot_append_bits(&b, w + split, x + split, n - split) != TG_OK) return 1;
if (tg_dot_merge(&a, &b) != TG_OK) return 1;
uint64_t bits = tg_i640_to_f64_bits(&a.sum);
```

Here `w` and `x` are arrays of `uint16_t` and `uint32_t` raw bits. Use `0 <= split <= n` and distinct states for simultaneous writes. Zero-initialize each state. Append and merge leave the destination unchanged on error. Self-merge doubles the represented sequence. The count includes zeros. Nonfinite inputs and counts above `UINT64_MAX` are refused. Send the complete state between workers. A rounded tile, a pruned row or its winning index cannot replace it.

**Why ten words suffice.** In units of $2^{-282}$, every product is an integer of magnitude less than $2^{506+32}=2^{538}$. Every partial sum of at most $2^{64}-1$ products therefore has magnitude below $2^{602}$. Signed 603 bits suffice. Ordinary unsigned addition with carries modulo $2^{640}$ represents the exact signed sum at each merge. The row length bound applies to this dot API. The argmax routine has its own per-tier workspace and the [F40 input kernel](exact_dot_f40.md) has a different input format.

**Why nine words cannot suffice for this contract.** Consider a deterministic streaming state with no access to past inputs. It must distinguish any two equal-length prefixes whose sums differ, whenever one can append a common suffix cancelling one sum. The other result stays nonzero even after rounding to binary64, since one unit is $2^{-282}$.

Let $P=255(2^{24}-1)2^{506}$ be the maximum product in these units. Every integer of magnitude below $(2^{63}-540)P$ can be built with fewer than $2^{63}$ products. Use copies of $P$ and expand the remainder in powers of two. Bits 0 through 536 are individual products because BF16 powers range from $-133$ to $127$ and binary32 powers from $-149$ to $127$. Bit 537 uses two copies of bit 536. Apply the sign and pad with zero products to length $2^{63}-1$. A cancelling suffix of the same length fits the budget. The interval contains more than $2^{601}$ integers, so **at least 602 bits** must survive even at this one length. That requires ten 64-bit words. The count is separate bookkeeping. Shorter rows or a restricted exponent range change the bound.

### When does a zero cost space?

An empty chunk and a chunk containing one zero product have the same sum. Only the first can merge into a state with `UINT64_MAX` terms. Even a representation that never displays a count must distinguish lengths to enforce this rule. For different lengths append enough zeros to just fill the shorter one. The [F40 row example](exact_dot_f40.md#one-row-this-header-used-to-get-wrong) uses both counts in one call. The full column count governs admission, and only nonzero products contribute to the arithmetic width.

**The exact sum and count together require 666 bits in the worst case.** This is a fixed-width information bound for arbitrary finite inputs and exact state recovery. Let $N=2^{64}-1$. At length $n$ the integer sum $q$ lies between $-nP$ and $nP$. Consecutive lengths occupy disjoint consecutive intervals under

$$c=Pn^2+n+q.$$

The first code at length $n$ is $Pn(n-1)+n$. Locate the interval containing $c$ to recover the count and subtract its centre to recover the signed sum. The total capacity $(N+1)(PN+1)$ is below $2^{666}$. Even the attainable interior alone needs more than $2^{665}$ states. At every length $n\ge540$, at most $n-540$ largest products and at most 539 terms for the remaining bits realize every $|q|\le(n-540)P$. Summing these widths yields at least $P(N-540)(N-539)>2^{665}$ states, since $P>3\cdot 2^{536}$ and $N-540>7\cdot 2^{61}$. Thus eleven 64-bit words suffice and ten cannot. The implementation keeps a separate count for direct merging. No claim about minimum execution time follows.

If the current count is supplied separately, the length need not be encoded twice. Likewise, [the winning labels alone](argmax_prescreen.md#what-do-the-missing-rows-tell-us) can be sufficient even when none of the scores can be recovered.

## Why tiers and intervals, and what broke without them

Every `bfloat16` weight `w` (`7`-bit mantissa) and `float32` activation `x` (`23`-bit mantissa) decomposes exactly into:

```text
w = s_w · 2^(E_w − 134),   |s_w| ≤ 255
x = s_x · 2^(E_x − 150),   |s_x| < 2²⁴
w · x = (s_w · s_x) · 2^(E_w + E_x − 284)
```

Grouping terms by exponent sum `t = E_w + E_x ∈ [2 .. 508]` allows the largest terms to be accumulated first. Unlike earlier tier heuristics that stopped after a fixed tier budget or checked float intervals without rigorous bounds:

1. **Multiply on demand.** The initial scan checks finiteness and zeros, indexes active tiers and counts nonzero contributions per row without computing products. Only terms in evaluated tiers of surviving rows require multiplication.
2. **Zero-float 640-bit accumulation:** With the product and length bounds above, a 10-limb (`640`-bit) signed two's-complement accumulator retains every subnormal and cancellation term without overflow or rounding error.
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

The measurement tool selects a BF16 `lm_head.weight`, falling back to `model.embed_tokens.weight` only if the head is absent. Inputs must contain complete, nonempty rows of little-endian binary32 values. It does not select arbitrary layer tensors.

```bash
cc -std=c99 -O3 -Wall -Wextra -Werror -Iinclude -o measure_tier_gemv tools/measure_tier_gemv.c
./measure_tier_gemv model.safetensors hidden.f32
```

An optional third argument sets the minimum number of tiers before screening for an early finish. The default is three. Zero permits the first check after the first active tier. A count above the available tiers keeps the full evaluation.

## Edges

| Edge | Behaviour |
| :--- | :--- |
| **Near-tie ambiguity** | Interval overlap prevents early exit; descends until exact margin separates or tiers exhaust. |
| **Exact ties** | Exhausts all active tiers on tied rows, selects the lowest tied row index, sets `exact_tie = 1` and `tie_count`. |
| **Subnormals & cancellation** | Bit-identical agreement with `exact_f40_to_f64_bits()` across `2^-133` + `±1.0` cancellation. |
| **Non-finite inputs** | Any `bfloat16` or `float32` Inf / NaN returns `TG_ERR_NONFINITE`. |

## Licence

Apache-2.0 (`LICENSE`).
