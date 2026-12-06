# RFC: Companion Zero-Copy Lossless 13-Bit BF16 Row-Mmap Layout (`bf16_wind13`)

> **Target Ecosystems:** `huggingface/safetensors` (Discussion / Companion Spec) & `ml-explore/mlx` (Custom Packed Dtype / Bandwidth Companion)
> **Hard Compatibility Rule:** **Zero breaking changes to `.safetensors` core format.** `safetensors` intentionally stays minimal and zero-copy; this RFC proposes a *companion row-mmap layout* (`~18.7%` smaller than raw BF16, `0.0` bit error, $O(1)$ random-access row seek) for weight distribution, LoRA base checkpoints, and CPU/NVMe bandwidth reduction.

---

## 1. The Problem: Why Generic Compression Breaks Zero-Copy Weight `mmap`

IEEE-754 `bfloat16` stores `[sign:1 | exp:8 | mant:7] = 16 bits/weight`.
- Standard archive compressors (`zstd`, `gzip`, `lz4`) shrink BF16 checkpoints by `18–22%`, **but destroy `O(1)` random-access row `mmap`**: reading row `r` of a weight matrix requires decompressing a stream or block first, allocating temporary RAM, and copying.
- Conversely, lossy quantization (`Q4`, `FP8`, `NF4`) saves memory **but alters weights**, which breaks exact reproducibility, bit-exact CI checks, and lossless base-weight distribution for LoRA fine-tuning.

## 2. Structural Observation on Real Trained BF16 Weights

In the trained BF16 weights measured, **every 2D weight row uses at most 32 consecutive exponent values** (`max_exp - min_exp <= 31`), leaving at least `224` of the `256` exponent values unused in each row. That is a measurement, not a law: a row holding an exact zero beside ordinary weights does not fit.
- `SmolLM2-135M-Instruct` (`134,479,872` 2D weights in all `211` 2D tensors, `204,672` rows): **`0` rows exceed span `31`**; the widest spans `28`; `13.0122` bits per weight over the whole model, `0` bit errors. `bf16wind inspect model.safetensors` prints all of this, with the count of rows at each span, in under a second.
- `Qwen3-0.6B` 4-bit, whose bfloat16 tensors are its quantization scales and biases (`394` tensors, `992,000` rows): **`0` rows exceed span `31`**; the widest spans `5` (`bf16wind inspect`, 2026-12-02).
- `SmolLM2-1.7B-Instruct`: a block of `9,437,184` consecutive BF16 weights (`18.87 MB`) read as `16,384 × 576`: **`0` of those 576-weight runs exceed span `31` (`max_span = 24`)**. That model's rows are `2,048` weights wide, so these runs are not its rows, and this is not a row measurement of it; the figures in section 4 are for the same block. Its real rows are measured by `bf16wind inspect` over its shards once they are on the measuring machine.

## 3. Proposed Companion Layout (`bf16_wind13`, Fixed Row Stride)

Store one 1-byte `min_exp` per row followed by `K` contiguous 13-bit descriptors:
```text
desc13 = (sign << 12) | ((exp - min_exp) << 7) | mantissa
row_bytes(K) = 1 + ceil(13 * K / 8)
```
- **Bit-exact lossless bijection** (`0.0` bit error, `0.0` perplexity change) whenever `max_exp - min_exp <= 31`.
- **Strict safety fallback:** Any row with `span > 31` returns `BF16_WIND13_ERR_SPAN_OVERFLOW` (`INAPPLICABLE`) — never silently clamps or corrupts an outlier.
- **$O(1)$ random-access row offset:** Row `r` starts at byte `r * row_bytes(K)` directly inside an `mmap` buffer — zero decompression table, zero entropy decoder, zero header per block.
- **Optional zero-byte-overhead ECC (`bf16_secded_inplace`):** The two lowest mantissa bits of each weight can optionally carry transverse `GF(16)` cubic parity (`560/560` weight-3 separation) for silent-data-corruption detection on disk/NVMe. That option is **not lossless**: it replaces those two bits of every weight.

## 4. Measured Benchmark on Real `SmolLM2-1.7B` (`16,384 × 576 = 18.87 MB` BF16, Apple M3 Single Thread)

*Measured outside this repository, in the research tree this page comes from, on that one block, and not by a program in this repository: the 1.7B checkpoint is not on the measuring machine now, so these figures are not reproduced here. This repository's own figures are the `SmolLM2-135M-Instruct` line below the table and, for speed, `make verify`: `504` to `991 MB/s` pack+unpack over six runs on a loaded machine (2026-12-02).*

| Format | Size (Bytes) | Bits/Weight | Lossless | $O(1)$ Row `mmap` | Throughput (1 Thread) |
| :--- | ---: | ---: | :---: | :---: | ---: |
| Raw BF16 (`.safetensors`) | `18,874,368` | `16.0000` | Yes | Yes | `mmap` direct |
| **`bf16_wind13.h` (C99)** | **`15,351,808`** | **`13.0139`** | **Yes (`0` err)** | **Yes** | **`436.7 MB/s` (pack+unpack)** |
| `gzip -1` | `15,137,010` | `12.8318` | Yes | No | `39.0 MB/s` (encode) |
| `zstd -3` | `14,715,318` | `12.4743` | Yes | No | `247.0 MB/s` (encode) |

On the whole of `SmolLM2-135M-Instruct` (all 211 2D tensors, `268,959,744` bytes), measured on 2026-12-02 by `tools/compare_compressors.py` in the kernels repository: `bf16_wind13` `13.0122` bits per weight, `zlib -9` `12.7084`, `lzma` `11.3380`.

*Honest trade-off:* `zstd -3` achieves `0.54` bpw tighter archival compression via entropy coding over the narrow 6–7 octave peak, whereas `bf16_wind13` preserves fixed-stride $O(1)$ row `mmap`, is one header of about 230 lines of zero-libc/zero-float/zero-mul C99, and unpacks on the fly in registers (ideal for CPU/NVMe streaming and Metal fused dequant/unpack kernels in MLX).

### Live Random-Row `mmap` Probe (`50,000` Random Row Seeks on `SmolLM2-1.7B`, `16,384 × 576`)
- **Raw BF16 `mmap` slice:** `0.018 µs / row` (`18,874,368` bytes mapped)
- **`bf16_wind13` `mmap` + register unpack:** **`0.776 µs / row`**, **`3,522,560` bytes (`18.66%`) saved**, **`chk_match = 1` (`0` bit errors across all `50,000` random rows)**
- **`zstd -3` / `gzip -1`:** Cannot perform $O(1)$ random-row `mmap` without full stream/frame decompression.

## 5. Minimal Integration Path (Zero Core-Spec Disruption)

*Status: proposed, not built. What exists today is the single header and the `bf16wind` program in this repository; the package and the Metal prototype below are the proposal.*

1. **Companion Python/C package (`bf16-wind13`):** Reads any standard `.safetensors` file, converts applicable 2D BF16 tensors to fixed-stride `.bf16w13` rows (passing non-BF16 or `span > 31` tensors through untouched), and exposes `mmap`-backed row slicing.
2. **Optional MLX Metal prototype:** One 13-bit bit-unpack kernel inside a Metal matmul tile cuts BF16 memory-bandwidth traffic by `18.7%` with zero accuracy loss on Apple Silicon unified memory.
