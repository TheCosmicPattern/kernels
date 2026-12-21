# What broke on the way to these eight headers

> **Navigation:** [`TheCosmicPattern`](https://github.com/TheCosmicPattern/TheCosmicPattern) › [`kernels`](../README.md) › **`docs/POSTMORTEM.md`** · [Header Guide](README.md) · [Open Statements](../OPEN_STATEMENTS.md)

This page records the results that did not work, with the numbers they were measured at, because they are what decided the design of everything in this repository. Except where a section points to a program that ships here, the runs below are not in this repository: they were made with research code that is not extractable as standalone files, on the checkpoints named in the [README](../README.md#measurement-conditions). Where a figure can be checked against something you can run or read, the page says how; where it cannot, it says so.

An earlier draft of this page, written before this repository was assembled, also listed what survived, with figures for each header. Several of those figures were wrong or were not reproducible from anything here (one said the error-correcting code sits in unused exponent slots; it sits in the two lowest mantissa bits). What survived is listed again below, each figure with the command in this repository that prints it.

## 1. Hamming codes on mantissas

`bfloat16` has a 7-bit mantissa, and the `[7,4,3]` Hamming code tiles all 128 seven-bit patterns into 16 radius-1 spheres. Snapping each mantissa to its nearest codeword looks like free 4-bit mantissa compression with a single-bit error structure built in.

Run on a 30-layer transformer (`SmolLM2-135M`), it destroyed the model:

- perplexity on the evaluation split, unmodified: `188.54`;
- with every mantissa snapped to its nearest codeword: `2,254.94`;
- with the normalization weights snapped too: `16,051.88`.

The encoding explains why a one-bit change can be large. For a normal BF16 value with exponent $e$, flipping mantissa bit 0 changes its value by $2^e/128$ in magnitude. Flipping bit 6 changes it by $2^e/2$. Both moves have Hamming distance one. Their numerical sizes differ by a factor of 64.

The converse occurs at a power of two. `0x3FFF` (1.9921875) and `0x4000` (2) are adjacent values with 15 differing bits. In the BF16 `model.norm.weight` tensor of SmolLM2-135M-Instruct, 575 of 576 exponent fields are `0x7F` or `0x80`. An earlier account said 576 near one. Reading the signed values gives a different measurement: 526 below two, five equal to two and 45 above. The tensor ranges from −2.125 to 3.34375. The exponent census alone cannot locate a signed value relative to two.

The failed inference equated one changed bit with a small numerical change. The encoding supplies the missing relationship between bit position and value. Finite-field equations can retain that encoding too; parity by itself does not establish a numerical error bound. In the surviving in-place code, the choice of the two lowest mantissa bits has an explicit cost measured on its page. In exact accumulation, complete products may be reordered because the required sum is unchanged. In the stream comparison, changing byte order can change the required answer. Each representation owes preservation to its actual use.

## 2. A one-stage bound that pruned nothing

A Cauchy–Schwarz bound on the output-vocabulary projection, applied in one stage to `576`-dimensional embeddings, removed `0.0%` of the vocabulary rows: the embeddings are close to isotropic, so the bound is never tight enough. Centring on the mean and bounding in two stages repaired it (`48.98%` to `51.26%` of the multiply-accumulates skipped, with the argmax unchanged). That repair is now [`argmax_prescreen.h`](argmax_prescreen.md), with every bound rigorous.

## 3. Pairing normalization layers without names

Identifying which normalization weights belong to which layer, from the tensors alone with their names hidden, reached `25` of `30` layers; adding the attention residual subspace raised it to `28` of `30`. It did not reach `30`: two interior layers have near-symmetric normalization profiles and are genuinely ambiguous without metadata.

## 4. Stacked levels in the shard localizer

Stacked levels narrow the search by skipping spans. At width 7 throughout, 14 of 100 single-bit trials missed the flip on the shipped 256 KiB shard. Width 31 held all 100 but saved almost nothing. The earlier 23 of 25 figure came from an unavailable harness and remains withdrawn.

**What changed on December 2.** A wider upper level with width 7 below kept the narrow bracket and improved the sample. With 31 above, 100 of 100 flips were inside the reported span in 2,267 comparisons on average, against 66,380 at one level. The separate 2 MiB run held 2,000 of 2,000 with 31 above and missed once with 15 above.

**What the sample missed.** A zero tail can follow either an empty list of closed spans or a nonempty one. Comparing `00` with `01` used to report agreement in one direction. The search now checks both span counts and input lengths. Mean comparison counts changed from 2,615 to 2,611 at width 7 throughout and from 70 to 69 with 15 above. The [one-level proof](mersenne_tess.md#use-it) explains why one changed bit is always bracketed on equal-length inputs and where stacking loses that guarantee.

## What survived

Each figure is printed by the command named, on the machine you run it on.

| header | what it is for | what the repository prints |
| :--- | :--- | :--- |
| [`bf16_wind13.h`](bf16_wind13.md) | lossless bfloat16 rows at 13 bits a weight, each row at a fixed offset | `bf16wind inspect` on `SmolLM2-135M-Instruct`: all 204,672 rows fit, widest span 28, 13.0122 bits per weight, 0 bit errors; `make examples`: the 1 KiB accumulator's 64 bucket sums exact on 65 rows |
| [`exact_dot_f40.h`](exact_dot_f40.md) | a BF16 × F40 dot product with one final rounding, including converted binary32 inputs | `make verify`: 24 of 24 orders bit-identical where float32 gives 0, 1 or 2 for an exact 2; `2^-41` recovered under cancellation; `make examples`: a row rounded wrongly until 2026-12-01, now right in nine stages |
| [`tier_gemv.h`](tier_gemv.md) | multiply-on-demand, zero-float 640-bit interval-certified exponent-tier matrix-vector argmax | `make examples`: near-tie failing twin resolved after descending ambiguous interval, 100/100 random queries match exact 640-bit exhaustive dots while skipping >50% of multiplies, subnormal `2^-133` + cancellation bit-exact with `exact_dot_f40.h` |
| [`argmax_prescreen.h`](argmax_prescreen.md) | the largest row of `W x` from part of the products | On the 49,152 × 576 output matrix, one survivor per input and 47.29% of products skipped. The old rounded comparison missed a gap of 2⁻⁸⁰. The unrounded replay confirms all 256 model winners and 300 example winners. |
| [`bf16_secded_inplace.h`](bf16_secded_inplace.md) | single-error correction and double-error detection in the two lowest mantissa bits, no bytes added | `make examples`: 224 of 224 single faults repaired, 24,976 of 24,976 double faults flagged, 31,136 of 1,848,224 triple faults repaired wrongly (43,680 before the rectangle bit) |
| [`mersenne_tess.h`](mersenne_tess.md) | finding which bytes of a large file changed | `make examples`: the composition law at 44 split points including both ends at all four widths; width 7 below and 31 above, 100 of 100 brackets equal the one-level result in 2,267 comparisons against 66,380 |
| [`epoch_stream.h`](epoch_stream.md) | a byte stream that can be entered anywhere, at no cost in size | `make examples`: 256 different framed bytes in each of 65,536 states; a damaged byte spoils at most two decoded bytes |
| [`safetensors_locate.h`](safetensors_locate.md) | bounded tensor-key, shape and range scanning | `make examples` and `make check-tools` distinguish metadata values, malformed fields, shape overflow and an actual empty extent. |

## Measured in the research code, not yet in this repository

The table records the author's research measurements. Each row identifies any subsequent replay and the code available to reproduce it. Two experiments now have standalone C99 headers. The [argmax prescreen](argmax_prescreen.md) bounds its binary64 rounding error, then compares any remaining contenders with unrounded integer scores. The [exponent-tier GEMV](tier_gemv.md) uses integer bounds and integer settlement throughout. Both certify the winner under their documented input and arithmetic conditions.

| result | as measured | where it lives |
| :--- | :--- | :--- |
| an interval-certified GEMV *(now shipped standalone as [`tier_gemv.h`](tier_gemv.md))* | 10 of 27 tiers summed, 17 skipped (63.0%) on a `down_proj` matrix of `SmolLM2-135M`, with the argmax unchanged. Run again on 2026-12-02 with its own module, in its certified mode and with the input its own main program uses, on `SmolLM2-135M-Instruct`: 11 of 27 tiers summed on layer 0's `down_proj` (59.3% skipped), 11 of 28 on layer 15's (60.7%) and 10 of 26 on layer 29's (61.5%), the largest output certified each time by exact rational intervals; its failing twin, a near-tie that stopping after the first tier gets wrong, is caught. A tier is the set of products whose two exponents have the same sum, and the tiers left out are the smallest terms: they hold 9.4%, 5.5% and 15.7% of the products of the three matrices. Rebuilt cleanly as `tier_gemv.h` with Pass-0 exponent indexing so unvisited fine tiers never execute integer multiplies `sw * sx`. | `include/tier_gemv.h` here & the research tree's fold directory |
| an ARM64 float-cast kernel in one 128-byte instruction-cache line | 31 instructions in 124 bytes; `0.169 ns` a word against `0.3253` for Apple Accelerate on one core (1.92×), over all 211 2D tensors of `SmolLM2-135M`. Run again on 2026-12-02 with its own gates on an Apple M3. The placement reader (`plc.c`) finds the matrix-vector loop of `rx_f6_dot16w` 124 bytes long, starting at the first byte of a 128-byte line. The kernel reads each weight from three byte planes: a sign; an exponent offset from one base per matrix, 3 bits plus a 2-bit winding, so 32 values; and the 7 mantissa bits as the four information bits of the nearest `[7,4,3]` codeword with a 3-bit route from it to the mantissa. That is 13 bits, the same count as `bf16_wind13.h`, and each weight is restored exactly in registers before it is multiplied. `gemv_w_check.py` runs it over all 211 matrices of `SmolLM2-135M-Instruct`: worst relative difference from a float32 product `2.2e-7`, which is accumulation order. One weight of the 134,479,872 (`3.1e-9`, in layer 27) lies outside its matrix's 32-value window; the kernel has no path for it and reads it as about `-9.5e-7`, which moves its row's result by `1.2e-7` of `1.56`; a base for each row, as `bf16_wind13.h` keeps, holds every weight. Speed: the figure the gate prints as Accelerate is numpy's `W @ x`, which under the interpreter here is OpenBLAS; the kernel beats it on one core (0.19–0.33 ns a word against 0.47–0.89, at load average 44–56). Accelerate's own `cblas_sgemv`, on one thread, on the same output-vocabulary matrix and input, took 0.060 ns a word against the kernel's 0.185 (best of 15, interleaved): it is about three times faster. What the kernel saves is the float32 copy of the weights: it reads 3 bytes a weight in these planes, 13 bits packed, where `cblas_sgemv` needs 4. | the research tree's fold directory (assembly) |
| SECDED healing of quantization scales | 6 injected NaNs healed to 0 in 1.1–1.9 ms in `DeepSeek-V2-Lite` layer 12; 4 tampered partner parities caught. Its whole-word repair is now in this repository as `bf16_ecc_heal_block_ranged()`, with the repair kept only if the whole code then matches (96 of 96 overwrites repaired; see the header's page for what it refuses and what it gets wrong). The DeepSeek checkpoint on the measuring machine stores its scales in float16, so the bfloat16 header does not apply to it as shipped. | the research tree's model interlay; `bf16_secded_inplace.h` here |
| folded rotary positions and signed displacement | Recheck of 2026-12-02. All 131,072 local indices lie within 2,048 places. The index and window number recover the position. With the sine sign corrected, the within-window inner product agrees to `8.88e-15` across 64 windows. Across 63 boundaries the reported errors were 2.91–6.32 with reflection alone, 0.18–0.49 with the sign corrected, and zero with full relative translation. The older 3.46–11.82 run is unavailable. The index bound says nothing about the range of the required relative angles. In AB-7's 211-token SmolLM2-135M trial, full attention and the clause cache ranked the answer first. The plain 16-position cache ranked it 16,926th. The clause cache held 16 active positions (737,280 bytes at float32, about 368 KB at half precision) plus a reserve of 49 for later retrieval. Total float32 storage was 3.01 MB against 9.72 MB for full attention. The earlier 7.08 MB figure does not describe this stream. No position in this trial crossed the model's 8,192 boundary. | research engine, AB-7 and the [Dossiers calculation](https://github.com/TheCosmicPattern/dossiers/blob/main/demonstrators/rope_way_extrapolation_and_barycentric_kv.py) |

## What to take from it

**Identify what must survive.** A Hamming distance, a numerical error, a sum and a byte sequence require different evidence. The same encoding can support several of these questions when the necessary associations remain available.

**What changed the pruning rate?** The original single-stage trial excluded no rows. The centered, staged calculation in the [public replay](argmax_prescreen.md) skipped 47.29% of products on 256 inputs. On two identical rows the same implementation did three times the exhaustive work. Compare retained rows, products and the exact winner on the same inputs.

**Which gap survives eviction?** Write a position as $p=kL+r$ with local index $r$. Reflection with a sign correction represents $f=r-(k\bmod 2)(L-1)$. The missing translation is $p-f=kL+(k\bmod 2)(L-1)$. With $L=2048$, positions 0 and 4096 have identical local indices and orientations. Their translation difference supplies the entire lag. Preserve the original coordinates when compacting the cache. A signed step from 8191 to 8192 at width 8192 would otherwise appear as $-16382$.

Even with correct coordinates, deletion changes participation. For a fixed query let the retained mass be $Z$ and its average $o$. Restoring a block of mass $B$ and weighted sum $S$ changes the average by $(S-Bo)/(Z+B)$. A zero-valued block with positive mass changes every nonzero average. A block with $S=Bo$ leaves this average intact. Other queries and later layers can still distinguish it.

**What did the preceding frame already retain?** In [epoch framing](epoch_stream.md), the original preceding frame supplies the residue needed to recover the current source byte. Saving the complete earlier state duplicates information for that use. Reading selected frames in a different order is safe when each retains its original predecessor. Deleting frames and treating the newly adjacent frame as that predecessor changes the first decoded byte after the omission. The distinction is in the retained incidence, even when all selected frame values remain unchanged.
