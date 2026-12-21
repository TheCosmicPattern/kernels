# Kernels — Zero-Dependency C99 Arithmetic, Lossless BF16 Storage & Certified Screening

> **Location:** [`TheCosmicPattern`](https://github.com/TheCosmicPattern/TheCosmicPattern) › Scale I (Bit & Register) › **`kernels`** · **Resolution:** Single-Header C99 Code & Benchmarks · **Mode:** Build & Audit · **Peers:** [`Rubicon`](https://github.com/TheCosmicPattern/Rubicon) (Hamming chart) · [`exact-residuals`](https://github.com/TheCosmicPattern/exact-residuals) (Python audits) · [`dossiers`](https://github.com/TheCosmicPattern/dossiers) (`BM-01`/`BM-02`) · [`relational-distinction`](https://github.com/TheCosmicPattern/relational-distinction) (formal Laws 1–4)

**Four float32 terms sum to `0`, `1`, or `2` depending on evaluation order — their exact sum is `2`.** Inside [`TheCosmicPattern`](https://github.com/TheCosmicPattern/TheCosmicPattern)'s 16-repository loop, `kernels` compiles the shared thesis directly into silicon: eight standalone C99 headers (`0` external dependencies, `0` heap allocations) retain the unrounded products, exponent windows, and parity bits that standard floating-point and weight layouts drop — delivering certified exact-argmax pruning and bit-exact lossless BF16 packing verified on real **`SmolLM2-135M-Instruct`** weights (`134,479,872` parameters).

---

## Headline Findings & All Eight Headers

Each single-header library appears once below with its verified result, exact contract, and explicit refusal boundary:

| Header | Headline Verified Finding | Exact Contract & Refusal Boundary |
|---|---|---|
| [`argmax_prescreen.h`](docs/argmax_prescreen.md) | Skips **47.29% of weight–input products** on real `SmolLM2-135M-Instruct` (`49,152 × 576` output head, `256` hidden states) while preserving **14/40** synthetic winners that float32 rounding loses. | Bounds candidates before settling the winner with exact arithmetic; `47.29%` counts products, not end-to-end wall-clock latency. |
| [`bf16_wind13.h`](docs/bf16_wind13.md) | Packs all **134,479,872 `SmolLM2-135M` BF16 weights** (`204,672` rows) bit-exactly to **13.0122 bits/weight** (`937`-byte fixed stride per `576`-weight row, **$O(1)$ random row access**, `504–991 MB/s` pack+unpack on M3 single core, `0` errors). | `1 + ceil(13K/8)` bytes per applicable row; explicitly refuses exponent spans above `31` and unrepresentable sizes. |
| [`exact_dot_f40.h`](docs/exact_dot_f40.md) | **0 error across all 24 column orders** on the cancellation witness (where float32 returns `0`, `1`, or `2`) and retains both `2⁻⁴¹` and the `2⁻¹³³` BF16 subnormal. | BF16 × F40 exact accumulation with a single final rounding; checked entrypoints refuse overlong rows and nonfinite weights. |
| [`tier_gemv.h`](docs/tier_gemv.md) | Retains **`2⁻²⁸²`** after catastrophic cancellation across **all 6 merge orders** of an `8,192`-column row and certifies early matrix-vector winners. | Keeps accumulated sum and element count strictly separate; refuses overflowing counts and nonfinite inputs. |
| [`bf16_secded_inplace.h`](docs/bf16_secded_inplace.md) | Balanced in-place BF16 SECDED cuts triple-bit miscorrections from **31,136 to 20,384** at **0 extra bytes** while repairing all `224` single-bit and flagging all `24,976` double-bit faults in the protected block. | Opt-in encoding repurposing the two lowest mantissa bits of partner weights; restores the *encoded* word when checks are intact. |
| [`mersenne_tess.h`](docs/mersenne_tess.md) | Single-level span comparison brackets **every single-bit change** on equal-length byte inputs while retaining the trailing suffix explicitly. | Width-7 stacks missed `14/100` flips; a wider upper fingerprint caught `100/100` in that sample (accidental-damage bracket, not a general multi-error or cryptographic guarantee). |
| [`epoch_stream.h`](docs/epoch_stream.md) | Bijective byte-for-byte stream framing: each frame and its original predecessor recover the exact source byte locally without a two-byte checkpoint. | Zero expansion (`1.000×`) and local decoding; adds no redundancy for detecting channel corruption. |
| [`safetensors_locate.h`](docs/safetensors_locate.md) | Indexes all **272 tensors** tiling `269,030,016` bytes on `SmolLM2-135M` with overflow-checked header parsing and zero heap allocation. | Distinguishes tensor names from metadata string values, refuses rank above `8`, and states explicit limits for unknown dtypes and JSON escapes. |

---

## Build & Verify Locally (No Model Download Required)

Each header compiles independently via standard integer types (`<stdint.h>`). Choose one through [the header guide](docs/README.md), or run all verification suites locally:

```sh
make verify        # CLI checks for five headers (prints notice when using generated weights)
make standalone    # compile each computation header in complete isolation
make examples      # exercise all eight headers
make check-tools   # build and challenge the file-loading measurement tools
```

The CLI and measurement tools use POSIX file access; `check-tools` also uses standard-library Python. Only `tools/hidden_states.py` requires NumPy. Model weights are obtained separately under their own licences.

---

## Why Keeping the Remainder Works in Silicon

Every header solves a concrete failure where discarding a small structural remainder flips the result downstream — the exact hardware instance of the residual laws formalized in [`relational-distinction`](https://github.com/TheCosmicPattern/relational-distinction) and [`axioms`](https://github.com/TheCosmicPattern/axioms):

- **Exact ties vs. rounded scores (`exact_dot_f40`, `argmax_prescreen`):** Permuting complete products preserves their exact sum. The shipped examples expose **nine distinct exact winning sets hidden behind four scores that all print as `1`** in float32 — the register-level twin of the truncation traps in [`exact-residuals`](https://github.com/TheCosmicPattern/exact-residuals).
- **Zero value vs. absent count (`tier_gemv`):** A zero product adds nothing to the sum yet still occupies an element count; keeping sum and count separate prevents silent scale drift during parallel tile merges.
- **Framing & boundary memory (`epoch_stream`, `mersenne_tess`):** Exchanging byte runs changes a span fingerprint, a zero-byte run alters downstream comparison, and a preceding frame retains a reset that vanishes if an interval is deleted without tracking its predecessor.
- **Weighted mantissa bits vs. flat Hamming distance (`bf16_secded_inplace`):** A flip in mantissa bit `6` shifts magnitude by `64/128` of a power of two whereas bit `0` shifts `1/128` — identical Hamming distance `1`, opposite numerical impact (proven structurally in [`Rubicon`](https://github.com/TheCosmicPattern/Rubicon) `C3` and empirically below).

Full contracts and proofs live in [the implementation guide](docs/README.md).

---

## Reproducing Checkpoint Measurements

```sh
./bf16wind inspect model.safetensors
python3 tools/compare_compressors.py model.safetensors
make tools
./measure_safetensors_locate model.safetensors
./measure_argmax model.safetensors hidden.f32
./measure_tier_gemv model.safetensors hidden.f32
```

The matrix tools select `lm_head.weight` (or tied token embeddings if the head is absent) against little-endian binary32 hidden-state rows generated by [`tools/hidden_states.py`](tools/hidden_states.py) for the supported Llama architecture.

- **Lossless row index vs. stream codecs:** Across all `211` 2D BF16 tensors of `SmolLM2-135M-Instruct`, `bf16_wind13` achieves `13.0122` bpw with $O(1)$ random row indexing (`937` bytes/row) compared with `12.7084` bpw (`zlib`) and `11.3380` bpw (`lzma`), neither of which supports indexed row lookup. Six loaded-machine runs on 2026-12-02 measured `504–991 MB/s` pack-and-unpack (`1,156 MB/s` in an earlier unloaded run).
- **Hardware & multi-checkpoint scope:** Recorded numbers ran single-core on an Apple M3 across separately obtained `SmolLM2-135M-Instruct`, `SmolLM2-1.7B-Instruct`, `Qwen3-0.6B` 4-bit, and `DeepSeek-V2-Lite-Chat` 4-bit where noted on each header's doc page. On `safetensors_locate`, the earlier `~74 ns/tensor` figure measured full enumeration, not named lookup. `make verify` uses generated weights when no default checkpoint is present and refuses explicitly supplied invalid files.

---

## What Broke on the Way Here (Honest Postmortem)

Snapping seven-bit BF16 mantissas directly to nearby `[7,4,3]` Hamming codewords sent recorded model perplexity from **`188.54` to `2,254.94`** (and to **`16,051.88`** when normalization weights were included). Because one mantissa flip can mean either `1/128` or `64/128`, unweighted Hamming distance supplies no numerical error bound — motivating `bf16_secded_inplace.h` instead of mantissa snapping and feeding directly back into [`Rubicon`](https://github.com/TheCosmicPattern/Rubicon) `C3` and [`exact-residuals`](https://github.com/TheCosmicPattern/exact-residuals).

The full **[`POSTMORTEM.md`](docs/POSTMORTEM.md)** preserves that failure alongside the one-stage bound that pruned nothing, ambiguous unnamed normalization layers, width-7 fingerprint misses, the correction that an ARM64 cast benchmark labelled "Apple Accelerate" actually ran OpenBLAS (real Accelerate was faster), and why folded rotary positions require relative translation across windows as well as orientation (connected to `WAY`-RoPE in [`dossiers`](https://github.com/TheCosmicPattern/dossiers)). The companion row-mmap layout and fused Metal consumer remain proposed in [`docs/RFC_ROW_MMAP.md`](docs/RFC_ROW_MMAP.md).

---

## Contribute & Workshop Connections

- **Open API work & reporting:** [`OPEN_STATEMENTS.md`](OPEN_STATEMENTS.md) · [`OUTSIDE_REPORTS.md`](OUTSIDE_REPORTS.md) (report counterexamples with input bits, expected output, and command) · [`ERRATA.md`](ERRATA.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [CI workflow](.github/workflows/verify.yml)
- **Security boundary:** Fault codes and fingerprints address accidental corruption, not cryptographic authentication ([`SECURITY.md`](SECURITY.md)).
- **Synergy across [`TheCosmicPattern`](https://github.com/TheCosmicPattern):** Pairs with [`dossiers`](https://github.com/TheCosmicPattern/dossiers) (synthetic `BM-01`/`BM-02` benchmarks), [`exact-residuals`](https://github.com/TheCosmicPattern/exact-residuals) (Python `.safetensors` and BF16 cliff audits), [`Rubicon`](https://github.com/TheCosmicPattern/Rubicon) (`[7,4,3]` chart reconciliation & `C3`), and [`relational-distinction`](https://github.com/TheCosmicPattern/relational-distinction) (formal residual algebra).

[Apache-2.0](LICENSE) · [Notice](NOTICE) · [Citation](CITATION.cff) · [AI assistance](AI_USE.md)

[Explore the connected mathematics](https://github.com/TheCosmicPattern/TheCosmicPattern/blob/main/ATLAS.md#where-did-the-missing-contribution-go) · [Workshop Root (`TheCosmicPattern`)](https://github.com/TheCosmicPattern/TheCosmicPattern)
