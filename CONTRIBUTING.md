# Contributing

This repository measures things. The highest-value contribution is a
**measurement that does not reproduce**, or a **baseline we got wrong**. An
objection does not have to arrive as a pull request: see
[`OUTSIDE_REPORTS.md`](OUTSIDE_REPORTS.md).

## What is claimed, so you know what to attack

Each header's behaviour is stated on its page under `docs/`, and every
behaviour stated there is a line printed by a program in `examples/` that exits
non-zero if the line stops holding. `make verify` runs a second set of checks
in `src/bf16wind.c`. Those are the claims a run on your machine can break:

| claim | where it is printed | run |
| :--- | :--- | :--- |
| `13.0139` bits per weight, every row read back bit for bit, a row that does not fit refused whole | `examples/bf16_wind13_example.c`, `src/bf16wind.c` | `make examples`, `make verify` |
| the same exact dot product in every column order, `2^-41` recovered under cancellation, a long or non-finite row refused | `examples/exact_dot_example.c`, `src/bf16wind.c` | both |
| all `224` single-bit faults in a block repaired, all `24,976` two-bit faults flagged, and `43,680` of the `1,848,224` three-bit faults "repaired" wrongly | `examples/bf16_secded_inplace_example.c` | `make examples` |
| the shard localizer's composition law exact; its stacked levels at width 7 missing a flip in 14 of 100 trials | `examples/mersenne_tess_example.c`, `src/bf16wind.c` | both |
| the stream framing one byte for one, damage staying within two decoded bytes and not detected | `examples/epoch_stream_example.c` | `make examples` |

The front page also gives figures measured **outside** this repository, on the
checkpoints it names: the comparisons with `zlib` and `lzma`, the FP32 drift,
and the pack speed of earlier days. It says which they are. A run that
contradicts one of them is just as welcome.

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
2. **No model weights, ever.** Not in the tree, not in a test fixture, not in a
   release asset. `.gitignore` and the CI check enforce it; keep it that way.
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
7. **Call nothing cryptographic.** The error-correcting code and the shard
   localizer detect random corruption and careless edits. They have no key.
   See [`SECURITY.md`](SECURITY.md).
8. **Order-preserving structures for magnitudes; finite-field parity for
   framing.** This is the repository's first rule, learned the hard way (see
   the postmortem). A change that routes ordered magnitudes through an
   unordered code metric needs to explain why it is different.

## Verifying locally

```bash
make verify
make standalone
make examples
```

## Licensing

By submitting a contribution you agree that it is licensed under the
[Apache License, Version 2.0](LICENSE), including its Section 3 patent grant.
The algorithms are published as public prior art; see [`NOTICE`](NOTICE).
