# Security Policy

## Execution & threat model

- **Dependencies.** The Python modules run on the standard library alone. The
  C kernels build with `clang -std=c99` or `gcc`; nothing links a third-party
  library.
- **No model weights are distributed.** This repository contains no checkpoint
  data (see `.gitignore` and `NOTICE`). The reported measurements were taken
  against publicly distributed checkpoints obtained separately under their own
  licences.
- **Checkpoints are untrusted input.** The `.safetensors` readers here parse a
  JSON header and then `mmap` raw tensor bytes. Treat any checkpoint you did
  not produce as untrusted data: a hostile header can declare shapes, dtypes
  and byte ranges that do not match the file. The readers bound every offset
  against the file length before dereferencing it; if you find a path that does
  not, that is a bug worth reporting (see below).
- **Deterministic local computation.** No module opens a socket, interpolates a
  shell command, calls `eval`/`exec` on untrusted input, or unpickles data.
- **Compiled artifacts are not committed.** Shared libraries are built from the
  `.S` and `.c` sources in CI; checksums are published with each release. Do not
  trust a prebuilt binary that does not match a published checksum.

## The error-correction code is not a security mechanism

`bf16_secded_inplace.h` and the `GF(16)` cubic check detect and repair **random
bit corruption** — bit rot, a bad DMA, a truncated download — and will catch a
careless edit. They are **not** cryptographic. They have no key, they are not
collision-resistant, and an adversary who can write to a file can recompute
them. The same applies to the `mersenne_tess.h` rotation-hash pyramid: it is an
algebraic bit-rot and tamper *localizer*, not a MAC and not a Merkle tree. If
you need integrity against an adversary, use a keyed MAC or a signature.

## Reporting

For an out-of-bounds read on a malformed checkpoint header, an
algorithmic-complexity denial of service, or a CI workflow misconfiguration,
use **GitHub Private Vulnerability Reporting** rather than a public issue.
Include the minimal malformed file (or a script that generates it) and your
compiler and Python versions.

For a correctness defect — a claimed-lossless codec that loses a bit, a
claimed-exact dot product that drifts, a repair that silently miscorrects —
open a public issue with the exact command and output. Those are the defects
this repository most wants reported, and each will be recorded with your
attribution.
