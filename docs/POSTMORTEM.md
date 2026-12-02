# What broke on the way to these five headers

This page records the results that did not work, with the numbers they were measured at, because they are what decided the design of everything in this repository. Except where a section points to a program that ships here, the runs below are not in this repository: they were made with research code that is not extractable as standalone files, on the checkpoints named in the [README](../README.md#measurement-conditions). Where a figure can be checked against something you can run or read, the page says how; where it cannot, it says so.

An earlier draft of this page, written before this repository was assembled, also listed what survived, with figures for each header. Several of those figures were wrong or were not reproducible from anything here (one said the error-correcting code sits in unused exponent slots; it sits in the two lowest mantissa bits). The surviving headers are now described only on the [front page](../README.md) and on their own pages under `docs/`, where every behaviour is a line printed by a program that ships.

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

A Cauchy–Schwarz bound on the output-vocabulary projection, applied in one stage to `576`-dimensional embeddings, removed `0.0%` of the vocabulary rows: the embeddings are close to isotropic, so the bound is never tight enough. Centring on the mean and bounding in two stages repaired it (`48.98%` to `51.26%` of the multiply-accumulates skipped, with the argmax exact by certificate). That repair is one of the two results the front page lists as real and **not** in this repository.

## 3. Pairing normalization layers without names

Identifying which normalization weights belong to which layer, from the tensors alone with their names hidden, reached `25` of `30` layers; adding the attention residual subspace raised it to `28` of `30`. It did not reach `30`: two interior layers have near-symmetric normalization profiles and are genuinely ambiguous without metadata.

## 4. Stacked levels in the shard localizer

The shard localizer folds a file at several widths and compares the folds level by level to find a changed byte. The draft reported that at width 7 the stacked levels localized `23` of `25` single flipped bits (`92%`), with a comparison count that came from a harness that is not in this repository and is withdrawn. The run that ships, `make examples`, measures it here: on a 256 KiB shard and 100 single flipped bits, stacked levels at width 7 **miss the flip in 14 of the 100 trials**; at width 31 they are always right and save almost nothing; the flat scan of one level always brackets it. See [`docs/mersenne_tess.md`](mersenne_tess.md).

## What to take from it

**Never measure ordered magnitudes with an unordered code metric.** Keep ordered quantities on ordered carriers and give finite-field parity the jobs that do not care about order.

**A component that does nothing alone may still be needed.** The one-stage bound in section 2 pruned nothing; the same bound inside a two-stage cascade skips half the work. When an ablation shows a part doing nothing, check whether it was removed from the whole path or from a stub. (The draft supported this with further figures from key-value-cache experiments; those are not in this repository and are left to the write-up.)
