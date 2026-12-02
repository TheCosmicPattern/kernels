# What broke on the way to these five headers

This page records the results that did not work, with the numbers they were measured at, because they are what decided the design of everything in this repository. Except where a section points to a program that ships here, the runs below are not in this repository: they were made with research code that is not extractable as standalone files, on the checkpoints named in the [README](../README.md#measurement-conditions). Where a figure can be checked against something you can run or read, the page says how; where it cannot, it says so.

An earlier draft of this page, written before this repository was assembled, also listed what survived, with figures for each header. Several of those figures were wrong or were not reproducible from anything here (one said the error-correcting code sits in unused exponent slots; it sits in the two lowest mantissa bits). What survived is listed again below, each figure with the command in this repository that prints it.

## 1. Hamming codes on mantissas

`bfloat16` has a 7-bit mantissa, and the `[7,4,3]` Hamming code tiles all 128 seven-bit patterns into 16 radius-1 spheres. Snapping each mantissa to its nearest codeword looks like free 4-bit mantissa compression with a single-bit error structure built in.

Run on a 30-layer transformer (`SmolLM2-135M`), it destroyed the model:

- perplexity on the evaluation split, unmodified: `188.54`;
- with every mantissa snapped to its nearest codeword: `2,254.94`;
- with the normalization weights snapped too: `16,051.88`.

The reason is exact. A code that counts flipped bits does not know which bits matter. Flipping bit 0 of a mantissa moves a weight by `1/128` of its power of two (about `0.78%`); flipping bit 6 moves it by `64/128` (`50%`). Both are Hamming distance 1, so a radius-1 "correction" will throw away half a weight's magnitude to save one bit.

It is worse where a weight crosses a power of two. `0x3FFF` (`1.9921875`) and `0x4000` (`2.0`) are neighbours in value and 15 bits apart. In `SmolLM2-135M-Instruct`, 575 of the 576 weights of the final RMSNorm have exponent field `0x7F` or `0x80`: they lie on both sides of `2.0`, exactly where bit distance and distance in value disagree most. (This page and the front page said `576/576`, sitting at `~1.0`; read again from the checkpoint on 2026-12-02, it is 575, around `2.0`. Any copy of the checkpoint can be read to check it.)

Hence the rule every header here follows: **order-preserving structures for magnitudes; finite-field parity only for framing, error isolation and bit-selective indexing.** Relative-exponent winding (`bf16_wind13.h`) and carry-save accumulation (`exact_dot_f40.h`) are on the magnitude side. The `GF(16)` cubic code (`bf16_secded_inplace.h`), the `[8,4,4]` stream framing (`epoch_stream.h`) and Mersenne rotation (`mersenne_tess.h`) are on the parity side; the code is written into the two bits of each weight whose change moves it least, and the page for that header says what even that costs.

## 2. A one-stage bound that pruned nothing

A Cauchy–Schwarz bound on the output-vocabulary projection, applied in one stage to `576`-dimensional embeddings, removed `0.0%` of the vocabulary rows: the embeddings are close to isotropic, so the bound is never tight enough. Centring on the mean and bounding in two stages repaired it (`48.98%` to `51.26%` of the multiply-accumulates skipped, with the argmax unchanged). That repair is now [`argmax_prescreen.h`](argmax_prescreen.md), with every bound rigorous.

## 3. Pairing normalization layers without names

Identifying which normalization weights belong to which layer, from the tensors alone with their names hidden, reached `25` of `30` layers; adding the attention residual subspace raised it to `28` of `30`. It did not reach `30`: two interior layers have near-symmetric normalization profiles and are genuinely ambiguous without metadata.

## 4. Stacked levels in the shard localizer

The shard localizer folds a file at several widths and compares the folds level by level to find a changed byte. The draft reported that at width 7 the stacked levels localized `23` of `25` single flipped bits (`92%`), with a comparison count that came from a harness that is not in this repository and is withdrawn. The run that ships, `make examples`, measures it here: on a 256 KiB shard and 100 single flipped bits, stacked levels at width 7 **miss the flip in 14 of the 100 trials**; at width 31 they are always right and save almost nothing; the flat scan of one level always brackets it.

**Repaired, 2026-12-02.** The collision that hides a change happens in the levels above the bottom, so those levels get a wider fingerprint and the bottom keeps width 7's few-byte bracket. Width 7 below and 31 above held the flip in 100 of 100 trials in 2,267 comparisons on average, against 66,380 for the flat scan, and in 2,000 of 2,000 in a 2 MiB shard (2,521 against 527,223). Width 7 below and 15 above took 70 comparisons and missed once in 2,000. `make examples` prints the first two; see [`docs/mersenne_tess.md`](mersenne_tess.md).

## What survived

Each figure is printed by the command named, on the machine you run it on.

| header | what it is for | what the repository prints |
| :--- | :--- | :--- |
| [`bf16_wind13.h`](bf16_wind13.md) | lossless bfloat16 rows at 13 bits a weight, each row at a fixed offset | `bf16wind inspect` on `SmolLM2-135M-Instruct`: all 204,672 rows fit, widest span 28, 13.0122 bits per weight, 0 bit errors; `make examples`: the 1 KiB accumulator's 64 bucket sums exact on 65 rows |
| [`exact_dot_f40.h`](exact_dot_f40.md) | an exact dot product of bfloat16 weights and float32 inputs, the same in every column order | `make verify`: 24 of 24 orders bit-identical where float32 gives 0, 1 or 2 for an exact 2; `2^-41` recovered under cancellation; `make examples`: a row rounded wrongly until 2026-12-01, now right in nine stages |
| [`argmax_prescreen.h`](argmax_prescreen.md) | the largest row of `W x` from part of the products, every bound rigorous | `tools/measure_argmax.c` on `SmolLM2-135M-Instruct`'s `49,152 × 576` output matrix: 47.29% of the products skipped, one row left to settle exactly; `make examples`: 300 of 300 inputs give the exact argmax over all rows |
| [`bf16_secded_inplace.h`](bf16_secded_inplace.md) | single-error correction and double-error detection in the two lowest mantissa bits, no bytes added | `make examples`: 224 of 224 single faults repaired, 24,976 of 24,976 double faults flagged, 31,136 of 1,848,224 triple faults repaired wrongly (43,680 before the rectangle bit) |
| [`mersenne_tess.h`](mersenne_tess.md) | finding which bytes of a large file changed | `make examples`: the composition law at 43 split points and three widths; width 7 below and 31 above, 100 of 100 flips held in 2,267 comparisons against 66,380 |
| [`epoch_stream.h`](epoch_stream.md) | a byte stream that can be entered anywhere, at no cost in size | `make examples`: 256 different framed bytes in each of 65,536 states; a damaged byte spoils at most two decoded bytes |

## Measured in the research code, not yet in this repository

These are the author's measurements with research code that is not extracted as standalone files. Where a row says it was measured or read again here on 2026-12-02, that check is described in the row; otherwise a reader cannot run them from this repository, and they carry no more than the record that they were measured. A fifth, the exact output-vocabulary argmax (`48.98%` to `51.26%` of the products skipped in the research code, on hidden states from natural text), was brought in on 2026-12-02 as [`argmax_prescreen.h`](argmax_prescreen.md): its bounds in the research code were floating-point with a fixed slack of `1e-5`, which its example shows dropping the winning row, so it was rebuilt with every bound rigorous.

| result | as measured | where it lives |
| :--- | :--- | :--- |
| an interval-certified GEMV | `63.0%` of tiers skipped with the argmax unchanged. Measured again on 2026-12-02 with its own code on `SmolLM2-135M-Instruct` and a random input: 48.1% of the exponent tiers skipped on a `576 × 1536` matrix and 58.8% on the `49,152 × 576` output matrix, but the tiers it does sum hold 98.3% and 98.8% of the cells, and it forms every product before it starts. The skipped tiers are the smallest terms; the work saved is one to two percent. [`argmax_prescreen.h`](argmax_prescreen.md) answers the same question and skips 47% of the products. | the research tree's fold directory |
| an ARM64 float-cast kernel in one 128-byte instruction-cache line | 31 instructions in 124 bytes; `0.169 ns` a word against `0.3253` for Apple Accelerate on one core (1.92×), over all 211 2D tensors of `SmolLM2-135M`. Read on 2026-12-02: the "cast" writes each weight as a sign, a 3-bit exponent offset from a base, the four information bits of the `[7,4,3]` codeword nearest its mantissa and a 3-bit route to the mantissa, and returns it exactly. The basin and route together are the 7 mantissa bits, so the code changes nothing in size; what is smaller is the 3-bit exponent offset, a relative-exponent winding with a window of 8 values where `bf16_wind13.h` has 32. Measured on `SmolLM2-135M-Instruct`, the best 8-value window of each row holds 98.40% of the weights, but only 43 of 204,672 rows lie wholly inside one, so nearly every row needs an outlier list and fixed row offsets are lost. | the research tree's fold directory (assembly) |
| SECDED healing of quantization scales | 6 injected NaNs healed to 0 in 1.1–1.9 ms in `DeepSeek-V2-Lite` layer 12; 4 tampered partner parities caught. Its whole-word repair is now in this repository as `bf16_ecc_heal_block_ranged()`, with the repair kept only if the whole code then matches (96 of 96 overwrites repaired; see the header's page for what it refuses and what it gets wrong). The DeepSeek checkpoint on the measuring machine stores its scales in float16, so the bfloat16 header does not apply to it as shipped. | the research tree's model interlay; `bf16_secded_inplace.h` here |
| folded rotary positions with a one-bit chirality cocycle | 0 out-of-distribution angles to 131,072 tokens; cross-wall tear `8.88e-15` against `3.46`–`11.82` with the fold alone; rank-0 recall on `SmolLM2-135M` with a 368 KB key-value cache against 7.08 MB. Checked on 2026-12-02 against ordinary RoPE (64 dimensions, a 2,048-position window, 2,000 random pairs up to 200 apart): folding with the sign flipped on reversed passes keeps the inner product within one pass (largest difference `3.9e-13`) and does not across a pass boundary (largest difference `27.6`), because the folded offset there differs from the true one by `2·2048 − 1`. The research code's own tests compare only pairs inside one pass and a vector norm, which every rotation keeps; the cocycle-corrected cross-wall figure was not reproduced from them. | the research tree's engine and benchmarks |

## What to take from it

**Never measure ordered magnitudes with an unordered code metric.** Keep ordered quantities on ordered carriers and give finite-field parity the jobs that do not care about order.

**A component that does nothing alone may still be needed.** The one-stage bound in section 2 pruned nothing; the same bound inside a two-stage cascade skips half the work. When an ablation shows a part doing nothing, check whether it was removed from the whole path or from a stub. (The draft also cited the folded rotary positions here, with a cocycle taking the cross-wall tear to `8.88e-15`; that figure is the research code's and was not reproduced, as the table above records.)
