# Security Policy

## Execution & threat model

- **Dependencies.** The headers include `<stddef.h>` and `<stdint.h>` only.
  `src/bf16wind.c` and the examples add the C standard library for printing,
  timing and reading a file; `tools/compare_compressors.py` uses Python's
  standard library only. Nothing links a third-party library.
- **No model weights are distributed.** This repository contains no checkpoint
  data (see `.gitignore` and `NOTICE`). The measurements on the front page were
  taken against publicly distributed checkpoints obtained separately under
  their own licences.
- **Checkpoints are untrusted input.** `bf16wind verify` reads a
  `.safetensors` file's first eight bytes as the length of its header, skips
  the header without parsing it, and reads `256 × 576` weights after it. A
  header length over 100,000,000 bytes, a failed seek or a short read makes it
  use generated weights instead and say so on its first line. `bf16wind inspect`
  reads the header length, refuses one that does not fit the file, reads only
  what the JSON header needs (each tensor's dtype, shape and byte range), and
  skips any tensor whose byte range lies past the end of the file or does not
  match its shape; a malformed file of each kind was run through it on
  2026-12-02. `bf16wind pack` and `unpack` read the raw files they are given
  and stop at a short read. `tools/compare_compressors.py` checks the same
  ranges. If you find a read that is not bounded, that is a bug worth reporting
  (see below).
- **Deterministic local computation.** Nothing here opens a socket, runs a
  shell command or loads code at run time.
- **Compiled artifacts are not committed.** CI builds from source and runs the
  checks; the tree holds source only.

## The error-correction code is not a security mechanism

`bf16_secded_inplace.h` detects and repairs **random bit corruption** — bit
rot, a bad DMA, a truncated download — and will catch a careless edit. It is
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
