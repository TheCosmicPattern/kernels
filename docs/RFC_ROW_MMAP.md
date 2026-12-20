# Proposal for lossless BF16 rows at fixed offsets

This proposes a companion layout for safetensors and MLX, with no change to the existing tensor format. Each applicable row has a known byte offset and reconstructs every original weight bit. A 576-column row uses 18.66% fewer bytes. The companion package and fused Metal implementation are proposals.

---

## 1. What direct row access needs

IEEE-754 `bfloat16` stores `[sign:1 | exp:8 | mant:7] = 16 bits/weight`.
- The compressed streams measured below have no row index. Reading a row requires decoding preceding compressed data. Independently indexed blocks can provide bounded random access with their own index, decode and storage costs.
- Lossy quantization changes weights. This proposal instead retains every weight bit and packs rows independently, so no preceding row needs decoding.

## 2. Structural Observation on Real Trained BF16 Weights

In the samples below, every measured row or 576-weight run used at most 32 consecutive exponent fields (`max_exp - min_exp <= 31`). Either signed zero has exponent field 0. A row containing zero therefore fits when its largest field is at most 31. Field 32 is the first refusal. For instance, the BF16 words `8000 0f80` round-trip exactly; replacing `0f80` with `1000` exceeds the span. [Row codec and signed-zero example](bf16_wind13.md).
- `SmolLM2-135M-Instruct` (`134,479,872` 2D weights in all `211` 2D tensors, `204,672` rows): **`0` rows exceed span `31`**; the widest spans `28`; `13.0122` bits per weight over the whole model, `0` bit errors. `bf16wind inspect model.safetensors` prints all of this, with the count of rows at each span, in under a second.
- `Qwen3-0.6B` 4-bit, whose bfloat16 tensors are its quantization scales and biases (`394` tensors, `992,000` rows): **`0` rows exceed span `31`**; the widest spans `5` (`bf16wind inspect`, 2026-12-02).
- `SmolLM2-1.7B-Instruct`: a block of `9,437,184` consecutive BF16 weights (`18.87 MB`) read as `16,384 × 576`: **`0` of those 576-weight runs exceed span `31` (`max_span = 24`)**. That model's rows are `2,048` weights wide, so these runs are not its rows, and this is not a row measurement of it; the figures in section 4 are for the same block. Its real rows are measured by `bf16wind inspect` over its shards once they are on the measuring machine.

## 3. Proposed Companion Layout (`bf16_wind13`, Fixed Row Stride)

Store one 1-byte `min_exp` per row followed by `K` contiguous 13-bit descriptors:
```text
desc13 = (sign << 12) | ((exp - min_exp) << 7) | mantissa
row_bytes(K) = 1 + ceil(13 * K / 8)
```
- **Bit-exact reconstruction** whenever `max_exp - min_exp <= 31`. The codec does not change reconstructed weights; this is not a separate model-quality measurement.
- **Packing a matrix:** A row with `span > 31` returns `BF16_WIND13_ERR_SPAN_OVERFLOW`. The current `pack` command refuses the matrix. In that case `inspect` estimates the combined payload of packed and raw rows. Its bit-error count covers only the rows it could pack and unpack.
- **Direct access:** In a matrix of equally wide packed rows, row `r` begins at byte `r * row_bytes(K)`, including the one-byte minimum exponent in each stride. A mixed payload would need its own way to locate the rows. [Reproduce the three-row example](bf16_wind13.md#what-is-checked).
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

In this measurement, `zstd -3` used 0.54 fewer bits per weight. The row winding instead retains a fixed stride and bounded integer decoding per weight. A fused consumer could use that representation without materializing the whole matrix; the proposed Metal consumer remains unimplemented.

### Live Random-Row `mmap` Probe (`50,000` Random Row Seeks on `SmolLM2-1.7B`, `16,384 × 576`)
- **Raw BF16 `mmap` slice:** `0.018 µs / row` (`18,874,368` bytes mapped)
- **`bf16_wind13` `mmap` + register unpack:** **`0.776 µs / row`**, **`3,522,560` bytes (`18.66%`) saved**, **`chk_match = 1` (`0` bit errors across all `50,000` random rows)**
- **`zstd -3` / `gzip -1`:** These measured streams had no independently indexed row access.

## 5. Minimal Integration Path (Zero Core-Spec Disruption)

*Status: proposed, not built. What exists today is the single header and the `bf16wind` program in this repository; the package and the Metal prototype below are the proposal.*

1. **Companion Python/C package (`bf16-wind13`):** Reads any standard `.safetensors` file, converts applicable 2D BF16 tensors to fixed-stride `.bf16w13` rows (passing non-BF16 or `span > 31` tensors through untouched), and exposes `mmap`-backed row slicing.
2. **Optional MLX Metal prototype:** Decode the fixed-stride rows within a matrix-multiply tile. Compare actual traffic, throughput and outputs with the unpacked-weight computation; packed size alone establishes no speedup.
