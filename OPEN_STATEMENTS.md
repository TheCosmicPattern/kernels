# Guarantees and open work

Each header has a specific input contract. Its guide contains the argument,
working example and failure cases. A count from one model or one test population
applies to that experiment.

| Work | What can be relied on under its stated assumptions | Where to inspect it |
|---|---|---|
| Lossless BF16 rows | Exact reconstruction when the exponent span fits the format | [Row format](docs/bf16_wind13.md) |
| F40 dot product | One nearest-even rounding under its input and exponent contract; checked length and stage completion | [Arithmetic and limits](docs/exact_dot_f40.md) |
| Output screening | The bounds retain possible winners. Multiple survivors need full score comparison | [Screen and compare](docs/argmax_prescreen.md) |
| Integer scores | Exact sums across partitions, and early winners when the remaining intervals exclude rivals | [Sum, count and stopping condition](docs/tier_gemv.md) |
| In-place fault correction | One protected-bit error corrected and two detected per block with its stored code intact | [Both formats and triple-error limits](docs/bf16_secded_inplace.md) |
| Span comparison | One changed bit bracketed at one level on equal-length inputs | [Proof and stacking failures](docs/mersenne_tess.md) |
| Byte framing | Exact inversion, one preceding frame sufficient for local decoding | [State and omitted occurrences](docs/epoch_stream.md) |
| Tensor location | Bounded inspection of tensor keys, shapes and ranges | [Supported syntax and limits](docs/safetensors_locate.md) |

Open investigations include the following.

- Establish the conditions under which a stack of span comparisons can skip work
  while preserving the one-level guarantee.
- Independently review the F40 arithmetic across its full encoded exponent range,
  including representability after multiplication and the limits of the binary64 conversion.
- Extend the screening benchmarks to independent models, inputs and hardware.
  Product counts alone do not measure latency.
- Investigate further fault patterns, including damage to the stored check bits.
  An error report and a successful repair have different guarantees.
- Implement and assess the proposed [companion file format](docs/RFC_ROW_MMAP.md).
- Reconcile the historical rotary-position experiments with the actual displacement
  carried across windows. The [research table](docs/POSTMORTEM.md) retains their conditions.

Current issues and pull requests carry discussion and implementation status.
[Open an investigation](https://github.com/TheCosmicPattern/kernels/issues)
with a concrete input, claim or proposed proof. [ERRATA](ERRATA.md) retains
confirmed corrections. The earlier [release ledger](https://github.com/TheCosmicPattern/kernels/blob/afff45aae6d4a56f8b2827989d1de542340b5667/OPEN_STATEMENTS.md)
remains available at its historical revision.
