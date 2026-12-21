# Contributing

A measurement you cannot reproduce, an incorrect baseline or an input that
changes a claimed result is worth reporting. [Open a report](OUTSIDE_REPORTS.md)
with the command, expected result and actual output.

## Reproduce a result

Each page under `docs/` states the assumptions behind its claims. The examples
below fail on specific counterexamples. `make verify` runs additional checks
in `src/bf16wind.c`. A new case is especially useful when the previous examples
still pass. Build the checkpoint commands with `make bf16wind tools`.
For a sharded checkpoint, `bf16wind inspect` accepts multiple files.
`bf16wind verify` accepts one file containing an output head or tied embedding.
With no checkpoint argument it tries the default file and generates a small
matrix if that file is absent. The command prints which input it used.

| claim | where it is printed | run |
| :--- | :--- | :--- |
| `13.0139` bits per weight, every row read back bit for bit, a row that does not fit refused whole; the 1 KiB accumulator's bucket sums exact | `examples/bf16_wind13_example.c`, `src/bf16wind.c` | `make examples`, `make verify` |
| every row of a checkpoint measured, packed and read back: on `SmolLM2-135M-Instruct` 204,672 rows, widest span 28, 13.0122 bits per weight, 0 bit errors | `src/bf16wind.c` (`inspect`) | `./bf16wind inspect model.safetensors` |
| the winding's size beside `zlib -9` and `lzma` on the same tensors | `tools/compare_compressors.py` | `python3 tools/compare_compressors.py model.safetensors` |
| the same exact dot product in every column order where float32 gives 0, 1 or 2 for an exact 2, `2^-41` recovered under cancellation, a long or non-finite row refused | `examples/exact_dot_example.c`, `src/bf16wind.c` | both |
| [Four scores round to one](docs/argmax_prescreen.md#what-do-the-missing-rows-tell-us). Try changing which rows meet. The 9,600 comparisons require every exact winner, including ties. The larger example compares 300 inputs and tests a failing float rule. | `examples/argmax_prescreen_example.c` | `make examples` |
| 47.29% of output products skipped on the model, one survivor per input checked against unrounded scores on every row | `tools/measure_argmax.c` | `./measure_argmax model.safetensors hidden.f32` |
| 100/100 structured queries agree with exhaustive dots while skipping >50% of products. [Split a dot](docs/tier_gemv.md#split-a-dot-product-across-workers) and try changing where a zero lands at the count limit. | `examples/tier_gemv_example.c` | `make examples` |
| checkpoint output-projection tier and multiplication skip counts under exact integer interval pruning | `tools/measure_tier_gemv.c` | `./measure_tier_gemv model.safetensors hidden.f32` |
| Each layout repairs all 224 singles and flags 24,976 doubles in the protected block. Of 1,848,224 triples, 31,136 lead to wrong repairs in the default layout and 20,384 in the balanced layout. | `examples/bf16_secded_inplace_example.c` | `make examples` |
| shard composition at each split, the open suffix in both input orders and 232 zero runs. Retain the 14 misses in the width-7 stack and the 100 hits with width 31 above | `examples/mersenne_tess_example.c`, `src/bf16wind.c` | both |
| One-byte framing, exact decoding from the original predecessor and current frame, and the effect of replacing that predecessor. Damage stays local and is not detected. | `examples/epoch_stream_example.c` | `make examples` |
| Correct tensor-key selection, complete little-endian input rows, size overflow, empty dimensions and conversion failures | `tools/check_file_tools.py` runs the actual CLI and three measurement programs | `make check-tools` |

The front page also gives a few figures measured **outside** this repository,
on a checkpoint not distributed here, and says which they are; and
[`docs/POSTMORTEM.md`](docs/POSTMORTEM.md) lists the line's results that are
still in research code. A run that contradicts any of them is just as welcome,
and so is one that brings a research result in as a file that runs alone.

If anything does not reproduce on your machine, include your hardware,
compiler and version, the checkpoint and its revision hash if one was used, and
the full output.

## The negative results are load-bearing — do not remove them

[`docs/POSTMORTEM.md`](docs/POSTMORTEM.md) records what did not work, and why:
snapping mantissas to `[7,4,3]` codewords destroyed a model, because a code that
counts flipped bits does not know which bits matter; a one-stage bound pruned
nothing; blind layer-norm pairing stops at `28` of `30` layers; and stacked
levels in the shard localizer miss flips at width 7. A pull request that
improves a number must not delete the record of what failed to get there.

## Rules for a change

1. **No dependency.** Each header includes `<stddef.h>` and `<stdint.h>` and
   nothing else, and compiles alone under
   `cc -std=c99 -O3 -Wall -Wextra -Werror` (`make standalone`).
2. **No downloaded model weights.** Keep checkpoints out of the tree and release
   assets. Small synthetic matrices generated by tests are welcome; identify
   them as synthetic. The workflow rejects tracked checkpoint files.
3. **No compiled artifact committed.** The tree is source only.
4. **A claimed-exact path is exact.** If a function says it computes an exact
   result, a check compares it bit for bit with the exact value, beside a case
   that must fail.
5. **A claimed-lossless codec round-trips bit for bit** and says what it does
   with a row it cannot hold.
6. **State the inapplicable case.** `bf16_wind13.h` refuses a row whose
   exponents span more than 31 and writes nothing; `bf16_secded_inplace.h`
   changes the two lowest mantissa bits of every weight it protects. A change
   that adds a header states its own such case on its page.
7. **Keep the fault model explicit.** The error-correcting code and span
   comparison have accidental-fault guarantees, with stated limits.
   See [`SECURITY.md`](SECURITY.md).
8. **Show which order matters.** The [mantissa experiment](docs/POSTMORTEM.md)
   failed because equal bit counts can hide unequal changes in magnitude.
   The [shard example](docs/mersenne_tess.md) also tests the converse.
   A zero byte changes no XOR term of its own, yet its position changes the
   rotation. Try regrouping the same pieces and exchanging them. Check
   both input orders when the result refers to one file's offsets.

## Verifying locally

```bash
make verify
make standalone
make examples
make check-tools
```

The workflow runs these targets on Linux and macOS. Its isolated Python environment
includes NumPy so the optional hidden-state generator is exercised too. Locally,
`make check-tools PYTHON=/path/to/python` selects an interpreter; without NumPy only
that generator fixture is skipped. A changed file consumer
needs a fixture that reaches that executable, including a valid case and the
specific failure it used to accept. A successful header example does not test
a separate parser in a tool.

The public implementations and documentation are maintained together. Record
review and run history in issues and pull requests; keep API contracts and the
mathematics needed to use them in the files themselves.

## Licensing

By submitting a contribution you agree that it is licensed under the
[Apache License, Version 2.0](LICENSE), including its Section 3 patent grant.
The algorithms are published as public prior art; see [`NOTICE`](NOTICE).
