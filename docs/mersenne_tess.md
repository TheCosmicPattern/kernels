# `mersenne_tess.h` — find which bytes of a large file changed, without dividing or multiplying

One C99 file with `<stddef.h>` and `<stdint.h>` only. It is **not a cryptographic hash** and says so in its first comment: it detects accidental change — bit rot, a truncated download, a bad copy — and anyone who can write to the file can defeat it. This page shows two ways a change can pass it unseen, so you can judge that for yourself.

Everything this page says about the header's behaviour is a line printed by [`examples/mersenne_tess_example.c`](../examples/mersenne_tess_example.c), which `make examples` builds and runs, and which exits non-zero if any line stops holding.

## What it does

It keeps a small rolling fingerprint of a byte stream, `w` bits wide, where `w` is a number of the form `2^r − 1` (7, 31, 63). Each byte rotates the fingerprint by one bit and is XORed in.

Two things follow from that shape.

- **Fingerprints compose.** The fingerprint of two pieces joined end to end is computed from the two pieces' fingerprints and the second piece's length, without reading either piece again: `F(a‖b) = rotl(F(a), |b|) ^ F(b)`. So the fingerprint of a large shard can be assembled from parts fingerprinted separately, in any grouping.
- **The stream cuts itself into spans.** A span closes whenever the running fingerprint reaches a particular bit pattern, so span boundaries depend on content and not on fixed block positions. Comparing two files span by span brackets the first place they differ.

Rotation by a stream length is taken modulo `w` by folding bits, which is where "no divide, no multiply" comes from.

## Try it

```bash
make examples
```

or, by hand,

```bash
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o mersenne_tess_example examples/mersenne_tess_example.c && ./mersenne_tess_example
```

It needs no input file. It prints:

```text
  ok      F(a||b) = rotl(F(a), |b|) ^ F(b) at 43 split points, widths 7, 31 and 63
one flipped bit at byte 2500: 2 spans in 4096 bytes; first differing span 2 covers bytes [669, 4096)
  ok      one flipped bit changes the fingerprint and is bracketed by the span comparison
the same flip at width 7: 2022 spans; first differing span covers bytes [2500, 2503), found in 1264 comparisons
  ok      at width 7 the bracket is narrower than at width 31, and still holds the flipped byte
  ok      a buffer compared with itself reports no difference
  ok      two flips of the same bit 31 bytes apart leave the width-31 fingerprint unchanged
  ok      the same two flips are seen at width 63
  ok      one byte changed by 0x81 leaves the width-7 fingerprint unchanged
  ok      the same change is seen at width 31
  ok      the folded remainder equals k mod w for w = 31 and w = 63
  ok      for w = 10, which is not 2^r - 1, it does not: pass only such widths
PASS  every line above holds.
```

## Use it

```c
#include "mersenne_tess.h"

uint64_t whole = mtess_fold_bytes(buf, n, 31);                 /* one fingerprint */

uint64_t fa = mtess_fold_bytes(buf, cut, 31);                  /* or in two parts ... */
uint64_t fb = mtess_fold_bytes(buf + cut, n - cut, 31);
uint64_t same = mtess_compose(fa, fb, n - cut, 31);            /* ... joined: equals `whole` */
```

To bracket a difference, cut each file into spans with `mtess_sieve_bytes()`, fill an `mtess_level_t` for each, and call `mtess_localize()`; the example does exactly this. The caller supplies every array: one entry per input byte is always enough.

## The edges

Each row is a line of the run above.

| | what happens | what that asks of the caller |
| :--- | :--- | :--- |
| **Two changes that cancel** | The fingerprint is linear over XOR. Two flips that land on the same rotated position cancel: at width 31, the same bit in two bytes 31 bytes apart leaves the fingerprint **unchanged**. | Do not rely on one width. The same pair is seen at width 63. |
| **A width narrower than a byte** | At width 7 each byte is folded onto 7 bits, so bit 7 lands on bit 0 and a byte changed by `0x81` leaves the fingerprint **unchanged**. | Use a width of at least 8 bits for detection. Width 31 sees that change. |
| **Width and bracket size pull opposite ways** | Spans close often at a small width and rarely at a large one. On 4096 random bytes, width 31 made 2 spans and bracketed one flipped bit to 3,427 bytes; width 7 made 2,022 spans and bracketed it to 3 bytes, after 1,264 comparisons. | A single level is either coarse or slow to scan. The narrow brackets and low comparison counts on the front page come from several levels stacked, each cutting the level below; `make verify` builds that, and this example does not. |
| **Only widths of the form `2^r − 1`** | The remainder by bit-folding equals `k mod w` for 31 and 63. For 10 it does not. Nothing checks the width you pass. | Pass 7, 15, 31 or 63. |
| **Compiler** | The header calls `__builtin_clzll` and `__builtin_ctzll`, and `__builtin_bitreverse64` where Clang has it. | GCC or Clang. It is C99 plus those built-ins, not strict ISO C. |

## What else is checked

`make verify` runs this header's part of the suite in [`src/bf16wind.c`](../src/bf16wind.c): the composition law across a 294,912-byte split at width 31. The multi-level figures on the front page — comparisons to a bracket on a 10 MB shard, against a flat scan — were measured on a model file and are not among the lines `make verify` prints.

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
