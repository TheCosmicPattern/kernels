# Security Policy

## Execution & threat model

- **Dependencies.** The headers include `<stddef.h>` and `<stdint.h>` only.
  Examples use the C library. The CLI and measurement programs additionally
  use POSIX mapping and timing. Compression comparison and file-tool fixtures
  use standard-library Python. The optional hidden-state generator needs NumPy.
- **No model weights are distributed.** This repository contains no checkpoint
  data (see `.gitignore` and `NOTICE`). The measurements on the front page were
  taken against publicly distributed checkpoints obtained separately under
  their own licences.
- **Checkpoints are untrusted input.** The CLI and matrix tools use the same
  bounded tensor scanner. It checks supported field sizes and byte ranges,
  refuses overflowing shapes and ranks above eight, and distinguishes keys
  from metadata values. It is not a complete format validator; see
  [its exact limits](docs/safetensors_locate.md). An explicitly supplied invalid
  verification model is refused. Only an absent default model permits the
  labelled synthetic fallback.
- **File lifetime and byte order.** Mapped inputs must remain unchanged while
  in use. Disk BF16 and binary32 values are interpreted as little-endian.
  Matrix inputs must contain complete nonempty rows. Conversion validates
  dimensions and exact file size, refuses an input/output alias and checks
  writes and close. A failed write can leave a partial destination, which
  must not be used as a completed conversion.
- **Scope of execution.** Computation headers perform no file or network I/O.
  Test programs launch the repository's compiled tools on temporary fixtures.
- **Compiled artifacts are not committed.** CI builds from source and runs the
  checks; the tree holds source only.

## The error-correction code is not a security mechanism

`bf16_secded_inplace.h` detects and repairs **random bit corruption** — bit
rot or a bad DMA under the fault assumptions on its page. It is
**not** cryptographic. It has no key, it is not collision-resistant, and an
adversary who can write to a file can recompute it. Its page says what it does
beyond two flipped bits in a block. The same applies to the `mersenne_tess.h`
shard localizer: it locates accidental change, and is not a MAC and not a
Merkle tree. If you need integrity against an adversary, use a keyed MAC or a
signature.

## Reporting

For an out-of-bounds read on a malformed file, an algorithmic-complexity
denial of service, or a CI workflow misconfiguration, use the repository's
private vulnerability reporting (the **Report a vulnerability** button under
**Security**) rather than a public issue. Include the minimal malformed file
(or a program that generates it) and your compiler and version.

For a correctness defect — a claimed-lossless codec that loses a bit, a
claimed-exact dot product that drifts, a repair that silently miscorrects —
open a public issue with the exact command and output. Those are the defects
this repository most wants reported; how they are recorded is in
[`OUTSIDE_REPORTS.md`](OUTSIDE_REPORTS.md).
