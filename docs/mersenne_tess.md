# `mersenne_tess.h` — where can a changed byte be?

One C99 file with `<stddef.h>` and `<stdint.h>` only. It is **not a cryptographic hash** and says so in its first comment: it detects accidental change — bit rot, a truncated download, a bad copy — and anyone who can write to the file can defeat it. This page shows two ways a change can pass it unseen, so you can judge that for yourself.

The [C99 example](../examples/mersenne_tess_example.c) compares files in both orders. One byte `00` closes no span. One byte `01` closes one. Both leave a zero tail. Previously the comparison missed this change with `00` first, although the sieve already stored the decisive difference. The one-level comparison now reports byte zero either way.

## What it does

It keeps a small rolling fingerprint of a byte stream, `w` bits wide, where `w` is a number of the form `2^r − 1` (7, 15, 31, 63). Each byte rotates the fingerprint by one bit and is XORed in.

Two things follow from that shape.

- **Fingerprints compose.** The fingerprint of two pieces joined end to end is computed from the two pieces' fingerprints and the second piece's length, without reading either piece again: `F(a‖b) = rotl(F(a), |b|) ^ F(b)`. So the fingerprint of a large shard can be assembled from parts fingerprinted separately, in any grouping.
- **The stream cuts itself into spans.** A nonzero palindrome or a single mismatched mirror pair closes a span. The sieve records its fingerprint and end, then starts a fresh accumulator. A suffix can include bytes even when its final value is zero. The complete fingerprint is obtained by composing these recorded spans and the suffix using their actual lengths. Both byte and word inputs use the same closing law; the wider input only changes which value is folded. The example checks matching spans on every prefix of the 256-byte alphabet and recomposes the whole fingerprint for both byte and wide-word records.

**What does a zero occupy?** For a single byte `01` followed by $k$ zero bytes the whole fingerprint is $2^{k\bmod w}$. Put that byte last and the result is 1. Each zero rotates the previous value even though its own XOR contribution vanishes. The fingerprints agree exactly at whole turns. Span records can still differ there because the `01` closes at a different place. Regrouping adjacent pieces preserves the order. Exchanging them can change it.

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
  ok      composition agrees at 44 split points including both ends, widths 7, 15, 31 and 63
one flipped bit at byte 2500: 2 spans in 4096 bytes; first differing span 2 covers bytes [669, 4096)
  ok      one flipped bit changes the fingerprint and is bracketed by the span comparison
the same flip at width 7: 2022 spans; first differing span covers bytes [2500, 2503), found in 1264 comparisons
  ok      at width 7 the bracket is narrower than at width 31, and still holds the flipped byte
  ok      a buffer compared with itself reports no difference
  ok      262144 ordered byte comparisons and 28 suffix cases at widths 7, 15, 31 and 63
  ok      1028 prefixes retain the same byte/word spans and recompose the fingerprint
  ok      a single 1 before or after 232 zero runs agrees exactly at whole turns
  ok      two flips of the same bit 31 bytes apart leave the width-31 fingerprint unchanged
  ok      the same two flips are seen at width 63
  ok      one byte changed by 0x81 leaves the width-7 fingerprint unchanged
  ok      the same change is seen at width 31
  ok      the folded remainder equals k mod w for w = 31 and w = 63
  ok      for w = 10, which is not 2^r - 1, it does not: pass only such widths
100 single flipped bits in a 262144-byte shard, the flat scan of one level against the walk down many:
  width 31,  2 levels: many levels hold the flip 100 of 100 in 63 comparisons on average; the flat scan 100 of 100 in 62
  width  7, 47 levels: many levels hold the flip 86 of 100, miss it 11 times and report no difference 3 times, in 2611 comparisons on average; the flat scan 100 of 100 in 66380
  ok      the flat scan of one level brackets the flipped byte every time, at both widths
  ok      at width 31 the walk down many levels brackets it every time as well
  ok      at width 7 it does not: a 7-bit fingerprint can agree over a changed span, and the level below is then started past the change
  width  7 below, 31 above,  3 levels: holds the flip 100 of 100 in 2267 comparisons on average
  width  7 below, 15 above,  7 levels: holds the flip 100 of 100 in 69 comparisons on average
  ok      width 7 below and 31 above: all 100 brackets equal the flat scan's, with fewer than a tenth of its comparisons
  ok      width 7 below and 15 above: all 100 brackets equal the flat scan's, with fewer than a hundredth of its comparisons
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

Run `mtess_sieve_bytes()` on both files at the same width. Keep the lengths, closed spans and tails in two `mtess_level_t` records. Call `mtess_localize()` with one level on each side. A nonnegative result indexes the first differing span in the first file, or its open suffix at `n_ep`. Bounds are half-open in that file. If the second file simply appends a zero to a closed span ending at `n`, the first file has an empty suffix `[n,n)`. Reversal reports the added byte in `[n,n+1)`. A return of `-1` means the compared records revealed no difference. Compare the actual bytes and lengths to establish identity.

**Why one changed bit is enough at one level.** For equal lengths, all spans before the flip coincide. From the flip until either stream next closes a span, the difference is one rotating bit. If they close together their words differ. If only one closes, the ends or span counts differ. If neither closes, the tails differ. In every case the first differing span or suffix contains the flip. This covers all positions at the supported widths. Multiple changes can cancel.

For a stacked search use `mtess_ascent_deltas()` and `mtess_sieve_u64()` as in Part 3. Each array needs at most one entry per input element. An upper level can skip over the change. The measurements below compare search work after building the levels.

## The edges

**Detection and location.** A bit at position j within a byte followed by t
bytes reaches position (j+t) modulo the width. The example checks that
`01 00` and `00 02` both return 2 at every supported width. Combining
those reports cannot locate even one flip. Changing the rotation to eight
would change the index to j+8t and require a different composition rule.
For that separate design, residues modulo 31 and 61 locate one bit among
1,891 positions. Width 61 is outside this API. Three flips at indices
0, 31 and 61 imitate a single flip at 92 at both widths in that design.
Cancellation at each width hides different flips.

For a known single changed byte in a power-of-two buffer, comparing the
left half against saved subtree records takes 21 decisions at 2 MiB.
Recomputing each left half still visits 2,097,151 bytes. With no change
the same descent reaches the final byte, so check the candidate. A ratio
of decision counts across different indexes measures no elapsed speedup.

The displayed run uses a 256 KiB shard for Part 3. The earlier 2 MiB measurements are separate.

**Detection and location have different costs.** Start with two zero bytes. Changing the first to `01` or the second to `02` gives a whole-stream value of 2 at all four widths. The change is detectable in both cases. The four values alone leave the byte location ambiguous. The span comparison uses the recorded boundaries as well.

The comparison counts above assume both sets of span records already exist. For comparison, a binary search for one known changed byte in 2 MiB needs 21 decisions with exact saved half-range comparisons. Recomputing the left half of the candidate buffer for each decision visits $2^{20}+\cdots+1=2{,}097{,}151$ bytes, even if the reference values are already available. With identical input the same descent reaches the last byte, so the candidate still needs a direct check. These are operation counts for different indexes. The example does not time their construction or lookup.

| | what happens | what that asks of the caller |
| :--- | :--- | :--- |
| **Two changes that cancel** | The fingerprint is linear over XOR. Two flips that land on the same rotated position cancel: at width 31, the same bit in two bytes 31 bytes apart leaves the fingerprint **unchanged**. | Do not rely on one width. The same pair is seen at width 63. |
| **A width narrower than a byte** | At width 7 each byte is folded onto 7 bits, so bit 7 lands on bit 0 and a byte changed by `0x81` leaves the fingerprint **unchanged**. | Use a width of at least 8 bits for detection. Width 31 sees that change. |
| **Bracket size** | On 4,096 bytes the width-31 sieve closed two spans. The changed byte was in the 3,427-byte suffix. At width 7 the sieve closed 2,022 spans and the bracket was three bytes. | The narrow bracket took 1,264 comparisons. |
| **Width 7 throughout** | The stacked search took 2,611 comparisons on average against 66,380 at one level. Eleven brackets missed the flip and three searches found no difference. | A matching upper record can start the next search too late. |
| **Width 7 below, wider above** | Widths 31 and 15 above held 100 of 100 flips here in 2,267 and 69 comparisons on average. The earlier 2 MiB run held 2,000 of 2,000 at 31 and 1,999 at 15, averaging 2,521 and 100 against 527,223. | Use one level for the single-bit guarantee. A successful sample cannot establish the same guarantee for a stack. |
| **Only widths of the form `2^r − 1`** | The remainder by bit-folding equals `k mod w` for 31 and 63. For 10 it does not. Nothing checks the width you pass. | Pass 7, 15, 31 or 63. |
| **Compiler** | The header calls `__builtin_clzll` and `__builtin_ctzll`, and `__builtin_bitreverse64` where Clang has it. | GCC or Clang. It is C99 plus those built-ins, not strict ISO C. |

## What else is checked

`make verify` runs this header's part of the suite in [`src/bf16wind.c`](../src/bf16wind.c): the composition law across a 294,912-byte split at width 31. Stacked levels are exercised in Part 3 of the example, at one width and at two.

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
