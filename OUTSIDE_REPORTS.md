# Found a problem? — Kernels

[Find an existing report](https://github.com/TheCosmicPattern/kernels/issues) · [Open an issue](https://github.com/TheCosmicPattern/kernels/issues/new) · [Check a run](https://github.com/TheCosmicPattern/kernels/actions/workflows/verify.yml) · [Join an investigation](https://github.com/users/TheCosmicPattern/projects/2/views/2)

## How to report

Link the passage or failing run and describe what you expected and what happened. An input that contradicts a claim is enough. A suspected gap is welcome too. You can use the issue without submitting code.

Does an exact result change when you reorder the inputs? Name the [kernel](docs/README.md), give the input bits, the order and the reference answer. For performance results include the compiler, flags, hardware and workload. Distinguish synthetic inputs from a measured checkpoint.

## Before you write

Check [known corrections](ERRATA.md). If someone has reported the same case, add your evidence there. For a check that passes incorrectly, show the change it should have rejected.

## What will happen to it

Keep reproduction steps, discussion and linked repairs in the issue. Record confirmed errors and their evidence in [the errata](ERRATA.md), including unresolved cases. Preserve attribution and the original failure after repair.

## The limit of the claim

Compare [the stated scope](OPEN_STATEMENTS.md) with the actual proof or experiment. Which hypothesis is missing, or which stronger conclusion already follows? Link the exact step. A passing check establishes only what it exercised.
