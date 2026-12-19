# kernels — exact arithmetic for neural network weights

**The same four terms sum to `0`, `1`, or `2` in float32, depending on loop order. Here they sum to `2` in all `24` orders.** On `SmolLM2-135M-Instruct`, the output-head prescreen skips **`47.29%` of weight–input products** using bounds that keep the exact winner; lossless row storage uses **`13.0122` bits per weight** with `O(1)` row access and **`0` bit errors across `204,672` rows**. A separate in-place code repairs single-bit faults in the protected bits with **`0` extra storage bytes**.

Run `make verify` and `make examples` for the arithmetic and fault witnesses; the [measurement table below](#what-each-one-does-and-what-it-is-measured-against) gives the checkpoint commands and input counts. The `47.29%` is a product-count reduction on `256` hidden states, not end-to-end inference speed. Lossless packing keeps every weight bit; **in-place SECDED instead uses the two lowest mantissa bits of each weight for parity**, changing the weights while protecting their upper `14` bits.

Eight standalone, zero-dependency C99 headers (`-std=c99 -O3 -Wall -Wextra -Werror`) implement the distinction: **ordered arithmetic for magnitudes; finite-field parity for framing, locating, and healing.** Exact accumulation spans `200` octaves down to `2^-133`; the `.safetensors` locator finds tensor byte ranges without a JSON parser. The failed Hamming-snapping experiment and its perplexity measurements remain in [What broke on the way here](#what-broke-on-the-way-here) and [`docs/POSTMORTEM.md`](docs/POSTMORTEM.md).

- **Ordered magnitude (`bf16_wind13.h`, `exact_dot_f40.h`, `argmax_prescreen.h`, `tier_gemv.h`):** lossless `O(1)` row storage (`0` bit errors across `204,672` rows), `200`-octave exact accumulation down to subnormal `2^-133`, rigorous output-vocab pruning, and zero-float 640-bit interval-certified exponent-tier GEMV.
- **Unordered finite-field parity & locating (`bf16_secded_inplace.h`, `epoch_stream.h`, `mersenne_tess.h`, `safetensors_locate.h`):** `224/224` 1-bit heals & `24,976/24,976` 2-bit detections in 2 mantissa LSBs, `1.000×` bijective stream framing, divide-free shard fault localization, and zero-JSON ASan/UBSan-clean `.safetensors` byte-range locating (`272/272` tensors).
- **Hubs inside this repository:** grouped header guide in **[`docs/README.md`](docs/README.md)** · four published refutations & boundaries in **[`docs/POSTMORTEM.md`](docs/POSTMORTEM.md)** · companion format spec in **[`docs/RFC_ROW_MMAP.md`](docs/RFC_ROW_MMAP.md)**.

Each header compiles **alone** in an empty directory; no build system and no model weights are distributed.

> **Status: draft working form.** Scope and footing per statement: [`OPEN_STATEMENTS.md`](OPEN_STATEMENTS.md). Author-maintained errata (kept after fixing): [`ERRATA.md`](ERRATA.md). Independent objections: [`OUTSIDE_REPORTS.md`](OUTSIDE_REPORTS.md).

**Workshop connection.** The exact winner is certified by the retained prescreen bounds, not by a small observed output or an assumed negligible omitted sum. The [signed trajectory-return theorem](https://github.com/TheCosmicPattern/navier-stokes/blob/main/docs/analysis/trajectory_return.md) carries this accounting principle into a differential equation (with a distinct analytic stability proof). [Shared atlas](https://github.com/TheCosmicPattern/TheCosmicPattern/blob/main/ATLAS.md#when-the-missing-relation-becomes-the-next-calculation).

## Verify

```bash
make verify        # build the CLI and run every header's own checks
make standalone    # prove each header compiles alone in an empty directory
make examples      # build and run the smallest program that uses each header
```

Each command exits non-zero if anything it checks stops holding. They need a C99
compiler and nothing else, and together take a few seconds. With a checkpoint
on disk (none is distributed here), two more commands measure it whole:

```bash
./bf16wind inspect model.safetensors                     # every 2D bfloat16 row: span, packed size, round trip
python3 tools/compare_compressors.py model.safetensors   # the same tensors under zlib -9 and lzma (standard library only)
```

---

## What each one does, and what it is measured against

| header | what it does | measured |
| :--- | :--- | :--- |
| [`bf16_wind13.h`](include/bf16_wind13.h) | lossless `bfloat16` row storage by relative-exponent winding, with `O(1)` row access | on the whole of `SmolLM2-135M-Instruct` (`bf16wind inspect`): **`13.0122` bits/weight**, all `204,672` rows fit (widest span `28`), `0` bit errors — against `zlib -9` at `12.7084` and `lzma` at `11.3380` on the same tensors (`tools/compare_compressors.py`), both of which lose random access; `937 B` stride for a 576-weight row; `504`–`991 MB/s` pack+unpack over six runs of `make verify` on `2026-12-02` with the machine loaded (an earlier run recorded `1156 MB/s`) |
| [`exact_dot_f40.h`](include/exact_dot_f40.h) | multi-stage carry-save integer dot product with a sticky tail and certified-rounding early exit | **`0.0` drift across all `24` column permutations**, where a float32 accumulator gives `0`, `1` or `2` on a row whose exact sum is `2` (both printed by `make verify`); exact `2^-41` recovery under catastrophic cancellation; exact across `200` octaves including the `bfloat16` subnormal `2^-133` |
| [`argmax_prescreen.h`](docs/argmax_prescreen.md) | Which rows can still win? A sole survivor wins immediately. For multiple survivors compare full scores with `tier_gemv.h` before rounding. | **`47.29%` of products skipped** on the `49,152 × 576` output matrix of `SmolLM2-135M-Instruct`. All 256 sole survivors agree with the exhaustive unrounded scan. The example checks 300 inputs, a gap of 2⁻⁸⁰ and exact ties. The earlier float rule drops 14 of 40 winners where this screen keeps all 40. |
| [`tier_gemv.h`](include/tier_gemv.h) | multiply-on-demand, zero-float 640-bit interval-certified exponent-tier matrix-vector argmax (`t = E_w + E_x`) | `make examples`: near-tie failing twin (`1.0078125` vs `1.0 + 0.015625`) resolved cleanly without early mis-exit, `100` of `100` `256 × 256` queries match exact 640-bit exhaustive dots while skipping `>50%` of integer multiplies, subnormal `2^-133` + cancellation bit-exact with `exact_dot_f40.h` |
| [`bf16_secded_inplace.h`](include/bf16_secded_inplace.h) | single-error-correcting, double-error-detecting code carried **in the two lowest mantissa bits of every weight**: no bytes are added, and the weights change | **`0` extra storage bytes**, at the cost of two mantissa bits per weight (mean change `0.70%`, largest `2.34%`, in the run of `make examples`); all `224` 1-bit faults of a block repaired and all `24,976` 2-bit faults flagged, exhaustively; beyond two bits it is not a guarantee, as for any code of distance 4: of all `1,848,224` three-bit faults in a block, `31,136` are "repaired" wrongly — `12,544` fewer than before its spare bit became a rectangle check on `2026-12-02`; with the weights' exponent range known, a NaN, infinity or huge value written over one weight is repaired exactly (`96` of `96`) (all in `make examples`) |
| [`mersenne_tess.h`](include/mersenne_tess.h) | locate which bytes of a large shard changed, divide-free and multiply-free | exact `F(a‖b) = rotl(F(a), \|b\|) ⊕ F(b)` across a `294,912`-byte split. In `make examples`, on a 256 KiB shard and 100 single flipped bits: the flat scan of one level of spans brackets the flip every time; stacked levels at width 7 throughout **miss the flip in 14 of 100 trials**; **width 7 at the bottom and 31 above hold it in 100 of 100, in `2,267` comparisons on average against `66,380`** (and `2,000` of `2,000` in a 2 MiB shard, `2,521` against `527,223`). An earlier figure here (`103` comparisons against `15,547` on a 10 MB model file) came from a harness that is not in this repository and is withdrawn until a command reproduces it |
| [`epoch_stream.h`](include/epoch_stream.h) | framing for a byte stream that can be entered anywhere from a saved 2-byte state | **`1.000×`** — bijective, so framing costs nothing; damage stays local (a changed byte spoils one or two decoded bytes, a lost one at most one) but is **not detected**; `15/15` non-zero section shifts reported by its three-way split |
| [`safetensors_locate.h`](include/safetensors_locate.h) | find a tensor's exact byte range, dtype and shape in a `.safetensors` buffer, with no JSON parser, no allocation, no mutation and no out-of-bounds read on any input | on `SmolLM2-135M-Instruct` (`tools/measure_safetensors_locate.c`): all **`272`** tensors located, their byte ranges **tile the `269,030,016`-byte data region with no gap and no overlap** and agree tensor-for-tensor with an independent `json` parse; in `make examples`, a `"__metadata__"` value equal to a tensor's name is not mistaken for it (a naive substring scan is), and truncated or malformed input returns a status with no read past the buffer (AddressSanitizer- and UBSan-clean) |

`make verify` prints, on your machine: the bits per weight, the widest row
span (a row that does not fit stops it with an error), the row stride and the
pack speed; the permutation, float32, cancellation and
200-octave results; all four error-correction counts; the composition law
across the 294,912-byte split; and the framing round trip and the split's
section-shift count. If
one of those does not reproduce, that is the bug report this repository most
wants.

The whole-checkpoint figures are printed by `bf16wind inspect` and
`tools/compare_compressors.py` on a checkpoint you supply; the shard
localizer's comparison counts and the error-correction counts by
`make examples`. Until `2026-12-02` the compressor comparison (`12.80` and
`11.98` bits per weight, on a block of `SmolLM2-1.7B-Instruct`) and the float32
figure came from runs outside this repository.

**Deciding whether to drop one file into your own project?** Start with the
grouped documentation map in [`docs/README.md`](docs/README.md) (ordered
magnitude vs. finite-field parity vs. refutations and RFC), or jump straight to
any header's page: [`docs/exact_dot_f40.md`](docs/exact_dot_f40.md),
[`docs/argmax_prescreen.md`](docs/argmax_prescreen.md),
[`docs/tier_gemv.md`](docs/tier_gemv.md),
[`docs/bf16_wind13.md`](docs/bf16_wind13.md),
[`docs/mersenne_tess.md`](docs/mersenne_tess.md),
[`docs/bf16_secded_inplace.md`](docs/bf16_secded_inplace.md),
[`docs/epoch_stream.md`](docs/epoch_stream.md) and
[`docs/safetensors_locate.md`](docs/safetensors_locate.md). Each page explains
what the header computes, the smallest program that uses it (`make examples`
builds and runs all eight), and what its code does at the edges.

**Nothing here is cryptographic.** The error-correcting code and the shard
localizer detect *random* corruption — bit rot, a bad DMA, a truncated
download — and will catch a careless edit. They have no key, and anyone who can
write to a file can recompute them. For integrity against an adversary, use a
keyed MAC. See [`SECURITY.md`](SECURITY.md).

---

## What broke on the way here

Four results that did not work are published alongside the eight that did, in
[`docs/POSTMORTEM.md`](docs/POSTMORTEM.md). They are not a disclaimer; they are
the reason the numbers above are believable.

The sharpest one: `bfloat16` has a 7-bit mantissa, and the `[7,4,3]` Hamming code
tiles all 128 7-bit patterns into 16 radius-1 spheres. Snapping each mantissa to
its nearest codeword looks like free 4-bit compression with built-in error
structure. **Run on a real 30-layer transformer it destroyed the model** —
perplexity `188.54 → 2,254.94`, and `16,051.88` on normalization weights.

The reason is exact and it is the design rule for everything in this repository:
an unordered code metric is blind to positional bit significance. Flipping bit 0
of a mantissa moves a weight by `1/128 ≈ 0.78%`. Flipping bit 6 moves it by
`64/128 = 50%`. **Both are Hamming distance 1.** So a radius-1 "correction" will
cheerfully throw away half a weight's magnitude to save one bit of parity. It is
worst where a weight crosses a power of two: `0x3FFF` (`1.9921875`) and `0x4000`
(`2.0`) are neighbours in value and 15 bits apart, and in `SmolLM2-135M-Instruct`
575 of the 576 weights of the final RMSNorm lie on the two sides of `2.0`
(exponent field `0x7F` or `0x80`). Until `2026-12-02` this paragraph said
`576/576`; read again from the checkpoint, it is 575.

Hence the rule: **order-preserving structures for magnitudes; finite-field parity
only for framing, error isolation and bit-selective indexing.** Relative-exponent
winding and carry-save accumulation are on the magnitude side. `GF(16)` cubics,
`[8,4,4]` framing and Mersenne rotation are on the parity side. Nothing crosses.

Two other refutations: single-stage Cauchy–Schwarz output-vocabulary pruning
removed `0.0%` of rows (the repair was a two-stage mean-centered cascade), and
blind layer-norm pairing reaches `28/30` layers, not `30/30` — two interior
layers are genuinely ambiguous without metadata. The fourth is in the table
above: the shard localizer's stacked levels at width 7 miss a flipped bit in
14 of 100 trials, repaired by giving the levels above the bottom a wider
fingerprint.

---

## Measurement conditions

Measured against publicly distributed checkpoints, obtained separately under
their own licences and **not redistributed here**: `SmolLM2-135M-Instruct` and
`SmolLM2-1.7B-Instruct` (HuggingFaceTB), `Qwen3-0.6B` 4-bit (Qwen / Alibaba
Cloud), `DeepSeek-V2-Lite-Chat` 4-bit (DeepSeek). Hardware: Apple M3, single
core. See [`NOTICE`](NOTICE).

`make verify` falls back to synthetic data when no checkpoint is present, and
says so in its first line, so the suite is runnable with nothing downloaded.

---

## Related, and not claimed here

Three further results of the same line were measured with the author's research
code and **are not yet in this repository** as files that run alone: an ARM64
cast kernel in one instruction-cache line (`1.92×` Apple Accelerate on one core),
SECDED healing of quantization scales (its whole-word repair is now in
`bf16_secded_inplace.h`), and folded rotary positions with a one-bit cocycle.
[`docs/POSTMORTEM.md`](docs/POSTMORTEM.md) lists each with its figures and where
it lives. The output-vocabulary argmax was brought in on `2026-12-02` as
`argmax_prescreen.h`, and the multiply-on-demand 640-bit interval-certified
exponent-tier GEMV (`L36`) was rebuilt cleanly on `2026-12-04` as `tier_gemv.h`.

---

## Upstream

[`docs/RFC_ROW_MMAP.md`](docs/RFC_ROW_MMAP.md) proposes the row-mmap format as a
**companion** to `safetensors` — no change to the core specification. A
spec-change request gets refused on sight; a companion format gets read.

[`safetensors_locate.h`](include/safetensors_locate.h) goes the other way: it
reads an unmodified `.safetensors` file as it lies, finding any tensor's exact
byte range without a JSON parser and without a byte read past the buffer — the
precursor an exact-arithmetic kernel needs before it can touch a weight.

---

## Citation, licence, AI use

[Apache-2.0](LICENSE) with the Section 3 patent grant; the algorithms are
published as public prior art — see [`NOTICE`](NOTICE).
Citation metadata: [`CITATION.cff`](CITATION.cff).
One author, solely responsible for the content; named on approved print editions of the papers and not in this repository.
AI tools were used as assistive technology under written constraints that
predate the results; [`AI_USE.md`](AI_USE.md) says what they are and where
they are written.
Contributing, and what this repository claims so you know what to attack:
[`CONTRIBUTING.md`](CONTRIBUTING.md).
