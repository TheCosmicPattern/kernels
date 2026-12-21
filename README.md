# Kernels — Zero-Dependency C99 Arithmetic, Lossless BF16 Storage & Certified Screening

**Four float32 terms sum to `0`, `1`, or `2` depending on evaluation order — their exact sum is `2`.** These eight single-header C99 libraries (`0` external dependencies, `0` heap allocations) preserve the exact unrounded products, carries, and check bits that standard floating-point and storage layouts discard — delivering certified exact-argmax pruning and bit-exact lossless BF16 weight packing verified directly on real **`SmolLM2-135M-Instruct`** weights (`134,479,872` parameters).

## Headline Findings

Every metric below is reproduced directly by the headers and measurement tools in this repository (click any header for exact bounds, APIs, and limitations):

| Capability | Bottom-Line Result | Scope & Verification | Header |
|---|---|---|---|
| **Certified Exact-Argmax Screening** | Skips **47.29% of weight–input products** on real `SmolLM2-135M-Instruct` (`49,152 × 576` output head, `256` hidden states; counts products, not wall-clock speed) while preserving **14/40** synthetic winners that float32 rounding loses. | Real checkpoint + exact C99 test suite | [`argmax_prescreen.h`](docs/argmax_prescreen.md) |
| **Bit-Exact Lossless BF16 Packing** | Packs all **134,479,872 `SmolLM2-135M` BF16 weights** (`204,672` rows) losslessly to **13.0122 bits/weight** (`937`-byte fixed stride per `576`-weight row, **$O(1)$ random row access**, `504–991 MB/s` pack+unpack on M3 single core, `0` bit errors). | Real checkpoint · bit-exact roundtrip | [`bf16_wind13.h`](docs/bf16_wind13.md) |
| **Order-Invariant Exact Dot & Merge** | **0 error across all 24 column orders** (where float32 gives `0`, `1`, or `2`), retains `2⁻⁴¹` and `2⁻¹³³` subnormals, and preserves **`2⁻²⁸²`** after cancellation across all `6` merge orders of an `8,192`-column row. | Standalone C99 · single final rounding | [`exact_dot_f40.h`](docs/exact_dot_f40.md) · [`tier_gemv.h`](docs/tier_gemv.md) |
| **Zero-Byte-Overhead Balanced ECC** | Opt-in in-place BF16 SECDED cuts triple-bit miscorrections from **31,136 to 20,384** at **0 extra bytes** (repurposing the two lowest mantissa bits to repair all `224` single-bit and flag all `24,976` double-bit faults in the protected block). | Exhaustive C99 fault injection | [`bf16_secded_inplace.h`](docs/bf16_secded_inplace.md) |
| **Zero-Copy `.safetensors` & Framing** | Indexes all **272 tensors** tiling `269,030,016` bytes with overflow-checked parsing, pairs bijective local byte-stream framing with single-bit span bracketing, and documents **what failed** (mantissa Hamming snapping sent perplexity `188.54 → 2,254.94`). | Real checkpoints + honest postmortem | [`safetensors_locate.h`](docs/safetensors_locate.md) · [`POSTMORTEM.md`](docs/POSTMORTEM.md) |

Each header compiles independently. Choose one through [the guide](docs/README.md), or build and run all eight headers locally without downloading a model:

```sh
make verify        # CLI checks for five headers
make standalone    # compile each computation header in isolation
make examples      # exercise all eight headers
make check-tools   # build and challenge the actual file-loading tools
```

The headers use standard integer types and allocate no memory. The CLI and measurement tools use POSIX file access; `check-tools` also needs standard-library Python. Only `tools/hidden_states.py` needs NumPy. Model weights are obtained separately under their own licences.

## What can otherwise disappear?

Permuting complete products preserves their exact sum. Exchanging byte runs can change a stream fingerprint. A zero product occupies a count even when it adds nothing. A preceding frame can retain a reset that disappears when an interval is deleted.

The examples make these differences consequential. They include nine exact winning sets hidden behind four scores printed as 1, a zero-byte run that changes later comparison, and a source byte recovered from its frame and original predecessor. The [arguments and implementations](docs/README.md) state which information each use requires.

## What each header does

| Header | Use | Evidence and boundary |
|---|---|---|
| [bf16_wind13](docs/bf16_wind13.md) | Lossless BF16 rows at fixed offsets | `1 + ceil(13K/8)` bytes per applicable row. On all 204,672 SmolLM2-135M-Instruct rows, 13.0122 bits/weight and zero reconstruction errors. Refuses exponent spans above 31 and unrepresentable sizes. |
| [exact_dot_f40](docs/exact_dot_f40.md) | BF16 × F40 accumulation with one final rounding | All 24 column orders agree on the cancellation example. Retains `2^-41` and the `2^-133` BF16 subnormal. Checked calls refuse overlong rows and nonfinite weights; hand-built F40 and conversion limits are stated on its page. |
| [argmax_prescreen](docs/argmax_prescreen.md) | Bound candidates before settling the winner exactly | Skipped 47.29% of products on 256 SmolLM2 hidden states. A float comparison loses 14 of 40 synthetic winners; the unrounded comparison retains them. |
| [tier_gemv](docs/tier_gemv.md) | Merge exact dots and certify an early matrix-vector winner | All six merge orders retain `2^-282` after cancellation in an 8,192-column row. Sum and count remain separate; overflowing counts and nonfinite inputs are refused. |
| [bf16_secded_inplace](docs/bf16_secded_inplace.md) | Protect upper weight bits without extra bytes | Replaces the two lowest mantissa bits. Both formats repair 224 singles and flag 24,976 doubles in the protected block with intact checks. The balanced format reduces triple miscorrections from 31,136 to 20,384. |
| [mersenne_tess](docs/mersenne_tess.md) | Compare closed byte spans and the remaining suffix | One level brackets every single-bit change on equal-length inputs. Width-7 stacks missed 14 of 100 flips. A wider upper fingerprint held all 100 in that sample; it is not a general multi-error guarantee. |
| [epoch_stream](docs/epoch_stream.md) | Byte-for-byte stream framing with local decoding | A frame and its original predecessor recover the source byte. The previous two-byte checkpoint is unnecessary for this use. Framing is bijective and adds no redundancy for detecting damage. |
| [safetensors_locate](docs/safetensors_locate.md) | Locate a tensor's key, shape, dtype and byte range | Distinguishes names in metadata values, validates supported field sizes without overflow and refuses rank above eight. Unknown dtypes and JSON escaping have explicit limits. |

## Measure a checkpoint

```sh
./bf16wind inspect model.safetensors
python3 tools/compare_compressors.py model.safetensors
make tools
./measure_safetensors_locate model.safetensors
./measure_argmax model.safetensors hidden.f32
./measure_tier_gemv model.safetensors hidden.f32
```

The matrix tools select `lm_head.weight`, or tied token embeddings if the head is absent. Input files contain complete rows of little-endian binary32 values. The [hidden-state tool](tools/hidden_states.py) generates such inputs for the supported Llama architecture.

The recorded SmolLM2-135M-Instruct measurements used all 211 two-dimensional BF16 tensors, 134,479,872 weights. Their winding took 13.0122 bits/weight, against 12.7084 for zlib and 11.3380 for lzma on the same tensors. Those compressed streams had no row index. A 576-weight packed row has a 937-byte stride. Six loaded-machine runs on 2026-12-02 measured 504–991 MB/s pack-and-unpack; an earlier run recorded 1,156 MB/s.

The prescreen measurement used the 49,152 × 576 output matrix and 256 hidden states. Its 47.29% reduction counts products, not end-to-end inference time. The locator measurement found 272 tensors whose ranges tiled all 269,030,016 data bytes. Its old approximately 74 ns/tensor timer measured enumeration, not named lookup.

These historical measurements used an Apple M3, one core, and separately obtained checkpoints including SmolLM2-135M-Instruct, SmolLM2-1.7B-Instruct, Qwen3-0.6B 4-bit and DeepSeek-V2-Lite-Chat 4-bit where their pages specify. `make verify` uses generated weights when the default checkpoint is absent and prints that fact. An explicitly supplied invalid checkpoint is refused.

## What broke on the way here

Snapping seven-bit mantissas to nearby Hamming codewords sent the recorded model perplexity from 188.54 to 2,254.94, and to 16,051.88 when normalization weights were included. One flipped mantissa bit can mean either `1/128` or `64/128` of a power of two. Equal bit distance alone supplies no numerical error bound.

The [postmortem](docs/POSTMORTEM.md) preserves that experiment, the one-stage bound that pruned nothing, ambiguous unnamed normalization layers, and the stacked fingerprint misses. It also records research results not shipped as standalone kernels. The ARM64 cast measurement originally labelled “Apple Accelerate” used OpenBLAS; the actual Accelerate comparison was faster than that kernel. Folded rotary positions require relative translation across windows as well as orientation. The source and limitations belong beside each result.

The [companion row-layout proposal](docs/RFC_ROW_MMAP.md) builds on the existing lossless codec. Its package and fused Metal consumer remain proposed.

## Contribute

[Open work](OPEN_STATEMENTS.md) identifies questions tied to the actual APIs. [Report a counterexample or measurement](OUTSIDE_REPORTS.md) with input bits, expected result and what ran. The [workflow](.github/workflows/verify.yml) exercises headers and real file consumers on Linux and macOS.

[Errata](ERRATA.md) retains corrections. [CONTRIBUTING](CONTRIBUTING.md) describes review and reproduction. These checks have finite scope; the proofs, input contracts and performance measurements need their own evidence.

The fault codes and fingerprints address accidental corruption. They are not cryptographic authentication; see [SECURITY](SECURITY.md).

[Apache-2.0](LICENSE) · [Notice](NOTICE) · [Citation](CITATION.cff) · [AI assistance](AI_USE.md)

[Explore the connected mathematics](https://github.com/TheCosmicPattern/TheCosmicPattern/blob/main/ATLAS.md#where-did-the-missing-contribution-go) · [TheCosmicPattern](https://github.com/TheCosmicPattern/TheCosmicPattern)
