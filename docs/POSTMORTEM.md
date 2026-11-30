# Draft Essay (`F4-HONEST-POSTMORTEM`): What Actually Broke When We Put `[7,4,3]` Hamming Codes Inside Real BF16 Transformers — And What Survived

> **Target Venues:** Hacker News, `r/MachineLearning`, `r/LocalLLaMA`, Engineering Blog, or ICML/NeurIPS *I Can't Believe It's Not Better (ICBINB)* Workshop.
> **Rule:** Every failure and every survivor below comes from live runs on `SmolLM2-135M`, `SmolLM2-1.7B`, `Qwen3-0.6B-Q4`, and `DeepSeek-V2-Lite-16B-MoE` (`BENCHMARK_MATRIX.json`, `FIELD_NOTES_AND_IMPLICATIONS.md`, `bf16_wind13.h`). Zero hype, zero coined jargon, 100% reproducible.

---

## 1. The Seductive Idea That Failed Spectacularly

IEEE-754 `bfloat16` has a **7-bit mantissa** (`0x00..0x7F`). The `[7,4,3]` Hamming code lives on **7 bits** and tiles all `128` bit patterns into `16` disjoint radius-1 spheres (4 bits per basin). On paper, snapping every 7-bit BF16 mantissa to its nearest `[7,4,3]` codeword looks like free 4-bit mantissa compression with built-in single-bit error structure.

**Then we ran it on a real 30-layer transformer (`SmolLM2-135M`). It blew up.**
- Baseline BF16 perplexity on our eval split: **`188.54`**.
- Snapping 7-bit mantissas to nearest `[7,4,3]` codewords (`basin_q4`): perplexity exploded to **`2,254.94`** (and **`16,051.88`** when applied to normalization weights).
- **Why it broke (the exact math — `CARRIER_BIAS`):**
  1. **Unordered Hamming distance is blind to positional bit significance.** In a 7-bit mantissa, flipping bit `0` changes a weight by $\pm 1/128 \approx 0.78\%$, whereas flipping bit `6` changes the weight by $\pm 64/128 = \pm 50\%$. Both have Hamming distance `1`, so `[7,4,3]` snapping happily throws away 50% of a weight's magnitude to save 1 bit of parity.
  2. **The `0x7F -> 0x80` RMSNorm carry cliff:** In `SmolLM2-135M`, **`576 / 576`** RMSNorm weights sit directly on the `0x7F -> 0x80` 7-bit carry boundary (`~1.0`), where a single unordered bit flip jumps across the exponent boundary.

## 2. Three Other Clean Refutations Along the Way

We logged every other failure honestly instead of hiding it:
1. **Single-stage Cauchy–Schwarz L2 `lm_head` pre-screening (`0.0%` pruned):** On isotropic `d=576` embeddings, a naive L2 norm bound prunes **zero** vocabulary rows. *(Repaired with a 2-stage mean-centered cascade: `48.98%–51.26%` MAC skip with `100%` exact argmax.)*
2. **Opaque tensor-name LayerNorm pairing (`28/30` layers, NOT `30/30`):** Attention residual-subspace pullback lifted blind norm identification from `25/30` to `28/30` layers, leaving `2` interior layers with near-symmetric norm profiles genuinely ambiguous without metadata.
3. **Emergent 7-bit pyramid tamper localization (`92%`, NOT `100%`):** At the 7-bit top terminus of `rx_tessellate.h`, rare hash collisions leave **`23/25` (`92%`)** single-bit flips localized exactly (`262.4×` fewer comparisons than a flat scan on a real `SmolLM2` shard, `59.2` vs `15,547` comparisons).

## 3. What Actually Survived — And Why Each Survivor Obeys the Carrier Rule

Once we stopped forcing Hamming codes onto ordered magnitudes and used **order-preserving structures for magnitudes** and **GF(2)/GF(16) algebra strictly for parity, framing, and bit-selective indexing**, five genuinely useful, zero-float / zero-multiply tools survived real-model testing:

| Survivor | Where Algebra Matches the Data | Measured Result on Real Models |
| :--- | :--- | :--- |
| **`bf16_wind13.h`** (Lossless 13-bit BF16 row codec + Headerless Situational `NOT`-Space) | Ordered exponent span: `max_exp - min_exp <= 31` across 100% of trained BF16 rows (`224/256` buckets empty), while the mantissas each row or segment does **not** use define the gap space $y_x = y_0 + x + k_{\mathrm{NOTs}}(x)$ | `SmolLM2-1.7B` (`18.87 MB` slice): **`13.0139` bpw (`-18.66%` lossless, `0` outliers, `0` bit err) at `460.9 MB/s`** pack+unpack with $O(1)$ row `mmap` & `0 float / 0 mul / 0 div`; `HeaderlessExaptedRepacker` (`RB-8`) reaches **`3.48` bpw row-multiset / `4.50` bpw self-segmented `NOT`-space** with **`0` header bytes** and **`0` snaps** |
| **`exact_dot_f40.h`** (Multi-stage carry-save F40 dot product) | Exact integer bit-alignment + residual carry-save + `(M, h, tau)` sticky tail trit + certified rounding early-exit | **`0.0` drift across all column permutations** (vs. FP32 `{0.0, 1.0, 2.0}`), exact `2^-41` recovery under catastrophic cancellation, exact across **`200` octaves + BF16 subnormal `2^-133`**, `0 float / 0 mul` |
| **`bf16_secded_inplace.h`** (`GF(16)` cubic zero-byte ECC) | Parity/burst separation lives inside the `224` unused BF16 exponent slots (`(a+b+c)^3 + a^3 + b^3 + c^3 != 0`) + seed-`0xA5` CRC8 partner check | **`560/560` weight-3 burst separation, `0` extra storage bytes, `2.3 GB/s`**, `100K/100K` 1-bit repair, `100K/100K` 2-bit detection (`0` silent miscorrections); live `DeepSeek-V2-Lite-16B` Q4 scale heal recovered `6/6` injected NaNs to `0` output NaNs in `1.53 ms` |
| **`mersenne_tess.h`** (Emergent shard tamper localizer) | Order-carrying `rotl_w(acc, 1) ^ x` algebra (`F(a\|\|b) = rotl(F(a), \|b\|) ^ F(b)`) | **`4,356.7×` fewer comparisons** than linear scan on a `10 MB` `SmolLM2-1.7B` shard (`103` comparisons to a 23-byte bracket at `522.1 MB/s`), zero mul/div |
| **Parity-folded RoPE + ambient-complement KV (`B4`)** | 1-bit `WAY` parity $w_{\mathrm{WAY}} = k \mathbin{\&} 1$ + conjugate sine twist + cross-octave chirality 1-cocycle $\chi = (k_1 \oplus k_2)\mathbin{\&}1$ + discarded-LSE reverse Bayes ownership + ambient-key-sum subtraction (routing only on the part of each key that the ambient sum does not already carry) | **`0` OOD angles & `0` wall jumps to `131,072` tokens**, **`0.0` cross-wall tear (`8.88e-15`)** under $\chi$ (vs. `3.46..11.82` when tested in 1-aspect isolation!), **Rank-0 (`"falcon"`) recall on live `SmolLM2-135M` at `B = 16` (`368 KB` KV vs. `7.08 MB`)**, and **`6,144×` (`49,144 / 49,152` tokens evacuated)** `4096+` bidirectional `FOR <-> AFT` `NOT`-vacuum selectivity |

## 4. The Two Takeaways Worth Stealing

1. **Never project ordered magnitudes through an unordered code metric.** Keep ordered quantities on ordered carriers (relative exponent winding, carry-save accumulators, situational `NOT`-gap number-set spaces), and reserve finite-field parity (`[8,4,4]`, `GF(16)` cubics, Mersenne rotation) for framing, error isolation, and bit-selective indexing.
2. **A component that fails in isolation can still be necessary — test the whole path.** Every one of our own cross-wall numbers says this. Folding the position index *alone* across the $L_0 = 2048$ wall leaves a dot-product tear of `3.46`–`11.82`; adding the one-bit chirality cocycle $\chi = (k_1 \oplus k_2)\mathbin{\&}1$ takes the same tear to `8.88e-15`. Subtracting the ambient key sum alone changes recall not at all; subtracting it *with* the folded index and the retained log-sum-exp ownership scalars takes recall to rank 0 at a 19x smaller KV cache. Single-stage Cauchy–Schwarz pruning removes `0.0%` of the vocabulary; the same bound after mean-centring, in two stages, removes `99.6%`–`99.98%` and skips half the multiply-accumulates with the argmax still exact by certificate.

   The practical form of this: **when an ablation shows a component does nothing, check whether you ablated it against the rest of the path or against a stub.** Four of the five survivors above were first measured as useless in one-aspect isolation. We nearly threw all four away.
