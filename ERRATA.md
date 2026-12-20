# Corrections and unresolved failures

This page concerns the software and claims in this repository. The earlier
[December release record](https://github.com/TheCosmicPattern/kernels/blob/afff45aae6d4a56f8b2827989d1de542340b5667/ERRATA.md)
preserves the original entries, including their withdrawals and work across other
repositories. Historical entries retain their original dates and scope.

## Arithmetic and storage

- **Subnormals in packed accumulation.** The first accumulator read exponent zero
  with an implicit leading one. Zero and subnormal terms were wrong. The example
  now checks all 64 buckets independently on 65 rows, including those inputs.
- **F40 stage limit.** Eight stages could omit the term resolving a rounding tie.
  The limit was raised. The nine-cluster example retains the original failure.
  The checked API also refuses a row above 1,536 columns. The unchecked API still
  truncates it. See [the exact argument and limits](docs/exact_dot_f40.md).
- **A successful zero after cancellation.** The checked F40 dot product
  returned zero for terms `1, 2^-126, -1`. Reversing the middle sign also
  returned zero. Wide exponent spans now use the existing scratch area to
  accumulate both signs exactly before subtraction and rounding. The
  [standalone example](examples/exact_dot_example.c) checks both signs,
  six column orders and thirteen consecutive exponents.
- **Prematurely rounded winners.** Two scans agreed after both rounded away
  a gap of $2^{-80}$. Comparison now uses complete integer scores. The
  [selection example](docs/argmax_prescreen.md#what-do-the-missing-rows-tell-us)
  verifies winning labels, ties and the actual index across 9,600 cases.
- **In-place correction changes weights.** Earlier descriptions placed the checks
  in unused exponent bits. They occupy two mantissa bits per weight. The guide
  states the precision cost and the unprotected final incomplete block.
- **Three-bit faults.** The original layout could mistake 43,680 triples for
  single faults in one protected block. The default rectangle check reduces
  this to 31,136. The opt-in balanced format reduces it to 20,384. Every
  correction still assumes the stated fault model. [Proof and exhaustive cases](docs/bf16_secded_inplace.md).

## Ordering and omitted context

- **A zero tail hid a changed span.** Comparing byte 00 with 01 used to disagree
  with the reverse comparison. Empty input and a zero byte could also agree.
  The comparison now retains span counts and input lengths. [One-level proof](docs/mersenne_tess.md#use-it).
- **Stacking can miss a change.** With width seven throughout, 14 of 100
  single-bit trials on the 256 KiB example miss the changed byte. Wider upper
  levels improve the sample. A general guarantee for those stacks remains open.
  The earlier 23-of-25 and 10 MB performance claims lack a reproducible harness.
- **Unnecessary framing checkpoint.** The guide required two saved state bytes
  for exact entry into a stream. The previous framed byte already contains the
  residue needed for the next output. [The new local API and proof](docs/epoch_stream.md)
  retain the existing framing format and establish the eight-bit state minimum.
- **File parsing differed between tools.** The measurement programs and CLI used
  substring scans that could select a metadata value as a tensor. They now use
  the same tensor locator and interpret disk values as little-endian words.
- **Invalid shapes could be accepted.** The locator skipped a consistency check
  after overflow and truncated ranks above eight. It now refuses overflow,
  preserves valid zero extents and reports unsupported rank. Missing required
  fields, repeated shape and a trailing escape have executable checks.
- **Conversion could claim an unwritten result.** Packing and unpacking ignored
  write and close failures, accepted unvalidated dimensions and could truncate
  their own input. They now validate complete matrices, refuse input/output
  aliases and report I/O failure. The file-tool checks retain the round trip,
  refused spans and unchanged-input cases; Linux also exercises `/dev/full`.
- **A partial input row was discarded.** The tier measurement previously used
  the integer quotient of input bytes by row width. Both matrix tools now
  refuse a trailing partial binary32 row instead of reporting a measurement
  on only the complete prefix.
- **Row-stride arithmetic could wrap.** The winding now computes the exact
  stride in bounded pieces and returns zero when it is unrepresentable.
  Callers refuse that result before allocation or pointer arithmetic.
- **A local export could discard a published improvement.** A matching source
  and output still omitted the balanced correction format. The release procedure
  now compares proposed bytes with the receiving Git revision as well.

## Measurement corrections

The [research table](docs/POSTMORTEM.md) retains the measurements and their limits.
The 1.7B experiment used 576-weight runs, rather than that model's true rows.
The ARM64 comparison labelled as Apple Accelerate actually used OpenBLAS.
Direct Accelerate was faster on the separately measured matrix.
The old 368 KB attention figure excluded retained reserve positions.
The folded-position experiment did not establish a cross-window recall result.
The tensor locator's old “locate rate” timed enumeration. The tool now names the
operation it times and checks names of every length.

Report further counterexamples through [issues](https://github.com/TheCosmicPattern/kernels/issues)
or [OUTSIDE_REPORTS](OUTSIDE_REPORTS.md). Include the input and actual result.
