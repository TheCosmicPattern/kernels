# Contributing

This repository measures things. The highest-value contribution is a
**measurement that does not reproduce**, or a **baseline we got wrong**.

## What is claimed, so you know what to attack

Every headline number here is a measurement on a named artifact against a named
baseline on named hardware. None of it rests on a conjecture. Specifically:

| Claim | Against | On |
| :--- | :--- | :--- |
| `51.26%` mean multiply-accumulate skip with **certified-exact** argmax | full `lm_head` GEMV | live `SmolLM2-135M-Instruct`, `d = 576`, vocabulary `49,152` |
| `0.169 ns/word` | Apple Accelerate `f32` at `0.3253 ns/word` (`1.92x`) | Apple M3, one core, all `211` 2-D tensors |
| `13.01` bits/weight, lossless, `0` bit errors, `O(1)` row `mmap` | `zlib -9` at `12.80`, `lzma` at `11.98` | `SmolLM2-1.7B` BF16 slice |
| `0.0` summation drift across every column permutation | FP32 MAC at `{0.0, 1.0, 2.0}` | synthetic worst case plus `200` octaves |
| `6` NaNs to `0` at `0` extra storage bytes | — | live `DeepSeek-V2-Lite-16B` layer-12 Q4 scales |

If any of those does not reproduce on your machine, that is the issue we most
want to see. Include your hardware, compiler, Python version, checkpoint
revision hash, and the full output.

## The negative results are load-bearing — do not remove them

Three refutations are published deliberately, and they are the reason the
positive numbers are believable:

1. **Snapping 7-bit BF16 mantissas to `[7,4,3]` codewords destroyed the model**
   (perplexity `188.54` to `2,254.94`, and `16,051.88` on normalization
   weights). An unordered code metric is blind to positional bit significance:
   flipping bit 0 moves a weight by `0.78%`, flipping bit 6 by `50%`, and both
   are Hamming distance 1.
2. **Single-stage Cauchy-Schwarz `lm_head` pruning pruned `0.0%`** of the
   vocabulary. The repair is a two-stage mean-centered cascade.
3. **Blind layer-norm pairing reaches `28/30` layers, not `30/30`.** Two
   interior layers are genuinely ambiguous without metadata.

A pull request that improves a number must not delete the record of what failed
to get there.

## Rules for a change

1. **No third-party runtime dependency.** Python modules use the standard
   library. C headers build under
   `clang -std=c99 -O3 -Wall -Wextra -Werror` with nothing linked.
2. **No model weights, ever.** Not in the tree, not in a test fixture, not in a
   release asset. `.gitignore` enforces it; keep it that way.
3. **No compiled artifact committed.** Shared libraries are built in CI from the
   `.S` and `.c` sources. Checksums go in the release, not binaries in the tree.
4. **A claimed-exact path is exact.** If a function says it computes an exact
   integer or rational result, it carries a check against `int` or
   `fractions.Fraction` and a control that fails.
5. **A claimed-lossless codec round-trips bit-for-bit** on real trained weights,
   not only on synthetic data, and reports its outlier count.
6. **State the inapplicable case.** The zero-overhead ECC needs unused exponent
   slots; on a tensor spanning all 256 exponents it is `INAPPLICABLE` and must
   say so rather than degrade silently.
7. **Call nothing cryptographic.** The `GF(16)` cubic check and the rotation-hash
   pyramid detect random corruption and careless edits. They have no key. See
   [`SECURITY.md`](SECURITY.md).
8. **Order-preserving structures for magnitudes; finite-field parity for
   framing.** This is rule 1 of the repository, learned the hard way (see the
   first refutation above). A change that routes ordered magnitudes through an
   unordered code metric needs to explain why it is different.

## Verifying locally

```bash
python3 -B test_suite.py
```

## Licensing

By submitting a contribution you agree that it is licensed under the
[Apache License, Version 2.0](LICENSE), including its Section 3 patent grant.
The algorithms are published as public prior art; see [`NOTICE`](NOTICE).
