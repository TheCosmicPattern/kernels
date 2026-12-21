# Choose a kernel

> **Navigation:** [`TheCosmicPattern`](https://github.com/TheCosmicPattern/TheCosmicPattern) › [`kernels`](../README.md) › **`docs/README.md`** · [Postmortem](POSTMORTEM.md) · [Open Statements](../OPEN_STATEMENTS.md)

Every header below preserves the exact piece of state that rounding, truncation, or flat framing otherwise drops — unrounded products, exponent windows, separate sum/count tracks, byte positions, or stored parity checks. Each computation header compiles independently as C99, and the examples require no model files. The CLI and measurement programs additionally use POSIX file access. Run `make verify standalone examples check-tools`; the file-tool checks require standard-library Python.

| Need | Header and argument | What to check before using it |
|---|---|---|
| Read any packed BF16 row directly | [bf16_wind13](bf16_wind13.md) | Every row must span at most 31 exponent steps. A zero among ordinary weights can put a row over the limit. In that case `inspect` estimates a mixed payload and `pack` refuses the matrix. |
| Accumulate BF16 × F40 with one final rounding | [exact_dot_f40](exact_dot_f40.md) | Use the checked API and finite inputs. Its 1,536-column limit and binary64 conversion limits differ from the next API. |
| Merge exact BF16 × binary32 dots across workers | [tier_gemv](tier_gemv.md) | Merge complete sums and counts. A zero product consumes a count; an empty chunk does not. |
| Find the winning row without every product | [argmax_prescreen](argmax_prescreen.md) | Compare survivors before rounding. Four scores print as 1. Their [intervals admit 15 possible winning sets](argmax_prescreen.md#when-only-score-intervals-are-available), and nine occur with a shared input. |
| Correct accidental faults without extra bytes | [bf16_secded_inplace](bf16_secded_inplace.md) | Encoding replaces two mantissa bits. Fault guarantees require intact stored codes. The opt-in balanced layout reduces triple miscorrections. |
| Bracket a changed bit in a byte stream | [mersenne_tess](mersenne_tess.md) | One level guarantees a bracket for one bit at equal lengths. Stacked levels can miss it; equal fingerprints do not establish equal bytes. |
| Decode selected framed bytes | [epoch_stream](epoch_stream.md) | Keep each frame's original predecessor. Their joint values recover the source byte; deleting the predecessor can change it. |
| Locate a tensor in a mapped file | [safetensors_locate](safetensors_locate.md) | The bounded scanner checks supported metadata fields and ranges. It is not a complete file validator. |

The [postmortem](POSTMORTEM.md) retains failed experiments and their consequences, including the distinction between local position and displacement across windows. The [companion-layout proposal](RFC_ROW_MMAP.md) separates implemented row packing from a proposed package and fused consumer.

[Open investigations](../OPEN_STATEMENTS.md) · [Known corrections](../ERRATA.md) · [Report a result](../OUTSIDE_REPORTS.md)
