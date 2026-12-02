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
100 single flipped bits in a 262144-byte shard, the flat scan of one level against the walk down many:
  width 31,  2 levels: many levels hold the flip 100 of 100 in 63 comparisons on average; the flat scan 100 of 100 in 62
  width  7, 47 levels: many levels hold the flip 86 of 100, miss it 11 times and report no difference 3 times, in 2615 comparisons on average; the flat scan 100 of 100 in 66380
  ok      the flat scan of one level brackets the flipped byte every time, at both widths
  ok      at width 31 the walk down many levels brackets it every time as well
  ok      at width 7 it does not: a 7-bit fingerprint can agree over a changed span, and the level below is then started past the change
  width  7 below, 31 above,  3 levels: holds the flip 100 of 100 in 2267 comparisons on average
  width  7 below, 15 above,  7 levels: holds the flip 100 of 100 in 70 comparisons on average
  ok      width 7 below and 31 above: every flip held, at width 7's narrow bracket, in a tenth of the flat scan's comparisons or less
  ok      width 7 below and 15 above: every flip held here in a hundredth of them or less (a 15-bit fingerprint can still collide: 1 miss in 2,000 flips in a 2 MiB run)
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

To bracket a difference, cut each file into spans with `mtess_sieve_bytes()`, fill an `mtess_level_t` for each, and call `mtess_localize()` with one level; Part 1 of the example does exactly this. To stack levels, build each one above from the one below with `mtess_ascent_deltas()` and `mtess_sieve_u64()`, as Part 3 does: **width 7 for the bottom level and 31 for every level above it**. That keeps width 7's few-byte bracket and is right in every trial run here, in a few percent of the flat scan's comparisons; 15 above is faster still and can, rarely, miss. The caller supplies every array: one entry per input byte is always enough.

## The edges

Each row is a line of the run above.

| | what happens | what that asks of the caller |
| :--- | :--- | :--- |
| **Two changes that cancel** | The fingerprint is linear over XOR. Two flips that land on the same rotated position cancel: at width 31, the same bit in two bytes 31 bytes apart leaves the fingerprint **unchanged**. | Do not rely on one width. The same pair is seen at width 63. |
| **A width narrower than a byte** | At width 7 each byte is folded onto 7 bits, so bit 7 lands on bit 0 and a byte changed by `0x81` leaves the fingerprint **unchanged**. | Use a width of at least 8 bits for detection. Width 31 sees that change. |
| **Width and bracket size pull opposite ways** | Spans close often at a small width and rarely at a large one. On 4096 random bytes, width 31 made 2 spans and bracketed one flipped bit to 3,427 bytes; width 7 made 2,022 spans and bracketed it to 3 bytes, after 1,264 comparisons. | A single level is either coarse or slow to scan, and it is always right: its bracket held the flipped byte in every trial of Part 3. |
| **Levels stacked at one narrow width** | Each level cuts the one below into spans, and a difference is followed from the top level down. At width 7 throughout, in Part 3, that took 2,615 comparisons on average against 66,380 for the flat scan, and in 14 of 100 trials it returned a bracket that does **not** hold the flipped byte (11) or reported no difference (3). A 7-bit fingerprint can agree over a changed span; the level below is then started past the change. At width 31 throughout it was right in every trial, and there are so few levels that it saves almost nothing. | Do not stack at width 7 throughout. Give the levels above the bottom a wider fingerprint (next row). |
| **Width 7 below, wider above** | The bottom level keeps width 7's bracket of a few bytes; the levels above, where the collision hid the change, use 31 or 15. Width 7 below and 31 above held the flipped byte in 100 of 100 trials here in 2,267 comparisons on average, and in 2,000 of 2,000 in a 2 MiB shard in 2,521 against 527,223. Width 7 below and 15 above held 100 of 100 here in 70 comparisons, and 1,999 of 2,000 in the 2 MiB run in 100. | Use 7 below and 31 above where a miss matters; 15 above where speed matters more and a rare miss can be confirmed by the flat scan. The levels are built by the caller (Part 3's `build_levels()`), so the widths are the caller's choice. Until 2026-12-02 this page only said to avoid narrow widths; the two-width stack is the fix. |
| **Only widths of the form `2^r − 1`** | The remainder by bit-folding equals `k mod w` for 31 and 63. For 10 it does not. Nothing checks the width you pass. | Pass 7, 15, 31 or 63. |
| **Compiler** | The header calls `__builtin_clzll` and `__builtin_ctzll`, and `__builtin_bitreverse64` where Clang has it. | GCC or Clang. It is C99 plus those built-ins, not strict ISO C. |

## What else is checked

`make verify` runs this header's part of the suite in [`src/bf16wind.c`](../src/bf16wind.c): the composition law across a 294,912-byte split at width 31. Stacked levels are exercised in Part 3 of the example, at one width and at two.

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
