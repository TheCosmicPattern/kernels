# `bf16_secded_inplace.h` — error correction for bfloat16 weights that adds no bytes, and what it takes instead

One C99 file with `<stddef.h>` and `<stdint.h>` only. It is **not cryptographic**: it corrects and detects accidental bit faults in memory or on disk, and anyone who can write to the weights can recompute it.

Read this first, because the header's name does not say it: **protecting a row changes the weights.** The code is stored in the two lowest mantissa bits of every weight. No byte is added, and those two bits are no longer the weight's own.

[`examples/bf16_secded_inplace_example.c`](../examples/bf16_secded_inplace_example.c) exercises both formats, every protected single, double and triple fault in one block, and the range-assisted repair cases below. Its conclusions depend on which data and stored-code bits may be damaged together.

## What it does

Weights are taken sixteen at a time, in pairs of blocks. For each block a 32-bit code is computed over the upper 14 bits of its sixteen weights — the sign, the whole exponent, and the top five mantissa bits — and written into the two lowest mantissa bits of the **other** block of the pair. Each block's code lives in its partner.

The decoder reports a matching code, a repaired bit, a detected multiple fault, or a failed checksum on the stored code. With the stored code intact, every single protected-bit fault is repaired and every double fault is flagged. The same verdicts do not certify an unrestricted fault history. Some triples resemble singles and are repaired wrongly; a rectangle check distinguishes additional cases. The run below counts both outcomes.

## Try it

```bash
make examples
```

or, by hand,

```bash
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o bf16_secded_inplace_example examples/bf16_secded_inplace_example.c && ./bf16_secded_inplace_example
```

The example generates its own weights. Its first checks print the following results. The balanced format runs next.

```text
encoding changed 444 of 576 weights; mean relative change 0.695%, largest 2.344%; bytes added: 0
  ok      encoding rewrites the two lowest mantissa bits of each weight and leaves the upper 14 bits alone
  ok      the largest change to a weight is more than one part in 128 and at most three
  ok      the last 10 weights of a 586-weight row, past the final pair of blocks, are not touched
  ok      every BF16 word admits all four low-bit settings in either format, including zero and infinity
  ok      encoding reverses the exact winning row at both zero and one
  ok      an undamaged encoded row reports every block clean and is not modified
single-bit faults in bits 15..2 of one block: 224 of 224 repaired exactly
  ok      every one of the 224 single-bit faults is located and repaired bit for bit
two-bit faults in one block: 24976 pairs; 24976 flagged, 0 wrongly "repaired", 0 not noticed
  ok      all 24,976 two-bit faults are flagged and none is miscorrected
three-bit faults in one block: 1848224 triples; 1817088 flagged, 31136 wrongly "repaired", 0 not noticed
  ok      every three-bit fault is noticed, but 31,136 of them (two flips in one weight, one in another at a shared bit) are "repaired" wrongly
  of the 43680 triples of that shape, 12544 put their rectangle across odd and even on both sides, and the rectangle bit refuses them
  ok      the reserved bit, now a rectangle check, refuses 12,544 of the 43,680; the rest differ from one flip by a rectangle it cannot see
  ok      a flipped low bit is reported as a corrupt code for the partner block, and is not repaired
  ok      one fault in each block of a pair: both repaired
one weight overwritten whole, 16 positions x 6 values: plain decoding flags 96 of 96; with the range 112..127 known, 96 of 96 repaired in their upper 14 bits
  ok      a NaN, an infinity, a huge or a tiny value written over one weight is repaired exactly in its upper 14 bits
  ok      its two low bits, which hold the partner's code, are not repaired: the partner reports a corrupt code where they changed
overwrite plus one flipped bit in another in-range weight: 2400 of 2400 refused; plus two flipped bits: 3200 of 10800 refused, 7600 "repaired" wrongly
  ok      with one more flipped bit elsewhere the whole-code check refuses the repair every time
  ok      with two more flipped bits in one other weight some repairs pass the check and are wrong: an even change moves no parity
```

The one-, two- and three-bit lines are exhaustive for one block: every single fault, every pair and every triple of faults among its 224 protected bits, not a sample.

## Use it

```c
#include "bf16_secded_inplace.h"

bf16_ecc_encode_row(row, n);          /* once: overwrites two bits of each weight */

bf16_ecc_stats_t st;
bf16_ecc_heal_row(row, n, &st);       /* any time later: repairs what it can */
if (st.multi_detected || st.parity_corrupt) {
    /* damage it could not repair: reload this row from a good copy */
}
```

`bf16_ecc_heal_block()` does one block and reports which weight and which bit it repaired.

`bf16_ecc_heal_block_ranged(blk, partner, emin, emax, &pos, &mask)` does the same and, where that flags a fault, repairs a weight overwritten whole: a NaN, an infinity, a huge or a tiny value, any number of changed bits. Give it the range of exponent fields the block's weights lie in (here 112 to 127). If exactly one weight is outside it, the column parity is that weight's change; the weight is restored, and the repair is kept only if the whole block then matches the whole stored code. This comes from the author's research code, where it healed injected NaNs in quantization scales; that version kept its repair without the check.

## The edges

Each row is a line of the run above.

| | what happens | what that asks of the caller |
| :--- | :--- | :--- |
| **Finite normal weights** | For fraction field $f$, replacing its low two bits changes the magnitude by at most $3/(128+f)$ of the original. In this run 444 of 576 weights changed, by 0.70% on average over all 576. | Measure the effect on your model. [`bf16_wind13.h`](bf16_wind13.md) preserves the full word. |
| **Zero, subnormals and infinities** | In the smallest bin, one fraction step is $2^{-133}$. With the same weight and a different partner, zero can become three steps, and one step can become three (a 200% increase). An all-ones exponent with zero fraction denotes infinity. Changing its fraction from 0 to 3 makes it a NaN. Both transitions can reverse. | Check whether your application relies on exact zeros or on preserving the distinction between infinity and NaN. |
| **One flipped bit among the upper 14** | Located and repaired exactly, in all 224 positions of a block. | The partner's stored code must be intact. |
| **Two flipped bits in one block** | Flagged, in all 24,976 pairs. None is "repaired" into a third value and none passes as clean. | Reload the row. The header cannot repair it. |
| **Three flipped bits in one block** | In the legacy layout, 31,136 of 1,848,224 triples are repaired wrongly. They differ from a singleton by an invisible rectangle. The odd/odd check detects 12,544 of the 43,680 triples of that shape. The balanced format below distinguishes more of those rectangles. | Confirm against a known-good copy when higher-weight faults are possible. The pre-2026-12-02 CRC covered 23 bits rather than 24; all 2,000 old-format blocks in the migration test were refused. Migrate from a verified clean copy. |
| **A flipped bit among the low two** | Those bits hold the partner's code. The partner reports a corrupt stored code and is left alone. The flipped bit is not repaired. | Restore a verified clean row before encoding again. Re-encoding unchecked data would certify its current damage. |
| **A row whose length is not a multiple of 32** | Blocks are processed in pairs. The weights past the last full pair — 10 of 586 in the run — are neither changed nor protected. | Pad, or protect the remainder some other way. |
| **One fault in each block of a pair** | Both protected-data faults are repaired in the example. | Their stored codes must remain intact. |
| **One weight overwritten whole** | The 96 supplied overwrites are flagged by plain decoding and repaired in their upper 14 bits with the known exponent range. Changed low bits holding the partner's code remain damaged. | The range must be warranted. Confirm the complete row, including its partner, before re-encoding. |
| **An overwrite and another fault in the same block** | With one more flipped bit in another weight, the whole-code check refuses the repair every time (2,400 of 2,400). With two more flipped bits in one other weight, the parities do not move, and 7,600 of 10,800 such cases are "repaired" wrongly. | Use the ranged repair where a second fault in the same block is unlikely, and confirm a repaired row against a good copy when it matters. |

## What else is checked

`make verify` runs this header's suite in [`src/bf16wind.c`](../src/bf16wind.c): each of the 560 triples of distinct weight positions has a combined cubic syndrome different from the candidate single-weight syndrome; 10,000 random one-bit faults repaired; 10,000 random two-bit faults detected with none miscorrected; and a block of memory wiped to zero is caught, because the code's checksum starts from a non-zero value.

## Optimal one-bit rectangle check (opt-in balanced format)

The original rectangle test distinguishes an odd/even checkerboard. That is a construction, not a bound. The actual protected scene is a 16-row, 14-column binary array. A rectangle changes two rows and two columns; it escapes the old column and weight-parity syndromes. The cubic syndrome excludes three distinct odd-weight positions because in GF(16) the difference from the candidate single position is the product of the three pairwise differences. Thus the only triple collisions with a singleton are three corners of a rectangle; each invisible rectangle gives exactly four miscorrectable triples.

**Theorem (optimal one-bit linear check).** For any binary mask M, the additional check is the parity of the selected cells. For columns i,j, let d be the number of rows k with M[k,i] != M[k,j]. An odd rectangle uses one of these d rows and one of the remaining 16-d. Exactly d(16-d) rectangles on those columns are detected. Since d(16-d)=64-(d-8)^2, across all 91 column pairs no mask detects more than 91*64=5824 rectangles.

Attain the bound by indexing rows by the sixteen vectors k in F_2^4 and columns by fourteen distinct vectors b=0,...,13. Put M[k,b]=parity(k & b). For distinct columns their difference is a nonzero binary linear functional on the sixteen rows; it has eight zeros and eight ones. Thus every column pair attains the upper bound simultaneously. The legacy odd/odd mask detects 8*8*7*7=3136. There are C(16,2)C(14,2)=10920 rectangles in total. The balanced mask detects 5824 and leaves 5096, hence 20384 triple aliases instead of 31136. This is optimal within the one-extra-linear-bit rectangle scene, not a guarantee against all multi-bit faults or all nonlinear codes.

The proof also explains how to design a distinguishing instrument: maximize the separation of *whole rival differences* that the retained measurements fail to see, rather than distribute the additional bit across coordinates uniformly by intuition.

The C99 implementation is in the same header; the legacy APIs keep their original encoding. For newly encoded or trusted-clean rows:

```c
bf16_ecc_encode_row_format(row, n, BF16_ECC_RECT_BALANCED);
bf16_ecc_heal_row_format(row, n, &st, BF16_ECC_RECT_BALANCED);
```

The block and ranged variants likewise take a final format argument. The balanced layout uses a distinct CRC initialization (0x5A instead of 0xA5). For a fixed 24-bit payload the CRC update is bijective in the old CRC state (the polynomial has constant term one), so the intact old and new format checks differ for every payload. Deliberately select the format; this is not cryptographic version authentication, and corrupted stored codes can collide. Do not re-encode possibly damaged data to migrate; start from a verified clean row. The two low bits are still repurposed and the unpaired tail remains untouched.

The same example program now runs both formats, including the legacy checks, 224 one-bit and 24,976 two-bit cases and all 1,848,224 protected-data three-bit cases in the balanced format: 1,827,840 flagged, 20,384 miscorrected, zero undetected. It tests refusal across the two intact formats, healing both blocks and range-assisted recovery. The proof establishes the optimum independent of test enumeration; the replay validates the code path. No throughput benchmark for the new format is claimed.


## What recorded fault syndromes can calibrate

The deterministic repair counts above concern fault patterns, not their probabilities. If the actual protected-data flips are independent Bernoulli events and the stored code is intact, any selected collection of linear parity bits has a known binary check matrix. Its full pre-repair syndrome distribution has the [exact identifiability law](https://github.com/TheCosmicPattern/Rubicon/blob/main/CHECKED.md#what-the-complete-syndrome-distribution-identifies-about-independent-faults): below half probability it determines the product of attenuations $1-2p_j$ at each distinct nonzero check column. Identical columns disclose the product rather than the individual rates; unbiased bits erase some characters, and signs of surviving characters disclose an additional quotient element. This can inform a calibration instrument's design, rather than mistaking the enumeration's equally weighted triples for observed failure rates. If the stored checks are themselves faulty, include their actual check columns and dependencies or use the joint model; the full decoder status (including nonlinear decisions) is not automatically this syndrome distribution. No change to the wire format or repair guarantee follows from the statistical model.

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
