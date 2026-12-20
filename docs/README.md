# `kernels` Documentation Index

Every header in [`../include/`](../include) compiles alone with `-std=c99 -O3 -Wall -Wextra -Werror`. Run `make verify` and `make examples`. The dot product preserves the sum when columns move together. The shard comparison uses rotation precisely because byte positions matter.

## 1. Ordered Magnitude & Carry-Calibrated Arithmetic

| Header Doc | What It Solves | Boundary & Key Check |
| :--- | :--- | :--- |
| [`bf16_wind13.md`](bf16_wind13.md) | Lossless `bfloat16` row storage (`13.0122` bpw on `SmolLM2-135M`) with `O(1)` random-row access | Exact for exponent span `<= 31`; refuses wider rows with `BF16_WIND13_ERR_SPAN_OVERFLOW` |
| [`exact_dot_f40.md`](exact_dot_f40.md) | Carry-save integer dot product with sticky tail and certified-rounding early exit | `0.0` drift across all `24` column permutations and `200` octaves down to `2^-133` |
| [`argmax_prescreen.md`](argmax_prescreen.md) | Cauchy–Schwarz bounds skip `47.29%` of vocabulary products in the model run | Keeps all exact ties, refuses Inf/NaN and leaves multiple survivors for unrounded comparison with `tier_gemv.h` |
| [`tier_gemv.md`](tier_gemv.md) | Multiply-on-demand, zero-float 640-bit interval-certified exponent-tier argmax | Resolves near-ties without premature early exit; bit-exact with `exact_dot_f40.h` |

## 2. Parity, framing and location

| Header Doc | What It Solves | Boundary & Key Check |
| :--- | :--- | :--- |
| [`bf16_secded_inplace.md`](bf16_secded_inplace.md) | `0`-extra-byte SECDED in the two lowest mantissa bits (`224/224` 1-bit heal, `24,976/24,976` 2-bit flag) | Lossy on 2 LSBs (mean `0.70%` change); non-cryptographic; distance-4 limit on 3-bit faults |
| [`mersenne_tess.md`](mersenne_tess.md) | Bracket a flipped bit, even when the final tail is zero | One level for the single-bit guarantee. Stacked levels can skip the change. |
| [`epoch_stream.md`](epoch_stream.md) | `1.000×` bijective stream framing with `O(1)` random entry from a 2-byte state | Keeps damage local (1–2 bytes) but does not detect corruption |
| [`safetensors_locate.md`](safetensors_locate.md) | Zero-JSON, zero-allocation `.safetensors` byte-range locator (`272/272` tensors, ASan/UBSan-clean) | Ignores `"__metadata__"` collisions; returns explicit status on truncated/malformed input |

## 3. Refutations & Upstream Specification

- [`POSTMORTEM.md`](POSTMORTEM.md) — Four failed analogies tested alongside the wins (including `[7,4,3]` mantissa snapping exploding perplexity `188.54 -> 2,254.94` and `16,051.88` on RMSNorm) and the three unported research results.
- [`RFC_ROW_MMAP.md`](RFC_ROW_MMAP.md) — Companion zero-copy `bf16_wind13` row-mmap layout proposal for `safetensors` / `mlx` with zero breaking changes to the core format.
