# Read any framed byte using its predecessor

`epoch_stream.h` maps each source byte to one framed byte. It preserves length and permits local decoding. The original sequential API keeps two bytes of state. **Ordinary random access needs just the preceding framed byte**, which is already in the stream.

The header includes only `<stddef.h>` and `<stdint.h>`. The framing table is a bijective labelling of all 256 bytes. Every received byte therefore has a decoding. The format supplies no corruption detection.

## Use it

```c
#include "epoch_stream.h"

epoch_state_t state;
epoch_init(&state);
epoch_encode_buf(&state, source, framed, n);

/* For a stream encoded from epoch_init(), and k < n. */
uint8_t value = epoch_decode_from_previous(k ? framed[k-1] : 0, framed[k]);
```

Read these positions in any order. Keep each byte beside its **original** predecessor for this calculation. Decoding a selected subsequence as though its members had been adjacent can change their values.

For sequential decoding, initialize a state and call `epoch_decode_buf()`. The existing state can also be saved and restored. Buffer functions permit exact in-place operation, or disjoint source and destination arrays. Other overlapping ranges require the caller to arrange a safe copy.

## What the state actually retains

Let $s_t$ be the surface decoded from framed byte $j_t$, and let $r_t$ be `whole XOR pin` after that byte. The implementation has

$$x_t=s_t\mathbin{\oplus}r_{t-1},\qquad
r_t=\begin{cases}0,&j_t\bmod16=0,\\s_t,&\text{otherwise.}\end{cases}$$

The surface and its reset condition are both available in $j_t$. Thus $j_{t-1}$ supplies exactly the state needed at $t$. At the first position the initialized residue is zero.

Keep the current frame fixed at hexadecimal `2A`. Its surface is decimal 39.

| Original preceding frame, hex | Surface | Residue left for the next byte | Source decoded at `2A` |
|---|---:|---:|---:|
| `00` | 0 | 0 | 39 |
| `10` | 30 | 0, because it resets | 39 |
| `01` | 1 | 1 | 38 |
| `2A` | 39 | 39 | 0 |

A nonzero surface can leave the same future residue as zero. A zero source can occur while that residue is nonzero. Forgetting which predecessor participates loses the distinction; reading the same adjacent occurrences in a different order does not.

**Why a checkpoint fits in one byte.** The sixteen zero-syndrome frames all leave residue zero. Each of the other 240 frames leaves a different noncodeword surface. There are 241 reachable residues, so eight bits suffice. Fewer than eight cannot distinguish them. The same next frame decodes to a different source byte for each residue.

The old `whole,pin` state additionally retains the absolute XOR prefix. Applying the same XOR change to both leaves all future input/output unchanged. Saving that history can be useful, but it is unnecessary for subsequent decoding alone.

## Which omitted occurrences matter?

Suppose a selection replaces the original predecessor $a$ with $b$, while keeping current frame $j$. The decoded source changes by

$$r(a)\mathbin{\oplus}r(b).$$

This is independent of $j$. Removing any run of frames affects the first retained byte after that run only when the old and new predecessor residues differ. Every later byte with its original predecessor decodes exactly.

An omitted frame with zero syndrome leaves residue zero even if its surface is a nonzero codeword. Conversely, a frame with a zero decoded source can retain a nonzero residue. A zero source byte, a reset and an absent frame have different consequences. This also explains the observed damage bound. One changed frame affects its own surface and the next residue. No later output depends on it.

All 256 framed bytes are admissible. The returned pin count records reset events. It cannot certify that a file arrived intact.

## Other alphabets and orientations

The argument needs no particular binary code. In any group, choose a bijective frame labelling and a reset set $A$. With prefix $W_t=W_{t-1}x_t$, anchor $P$, and surface $s_t=P^{-1}W_t$, let the anchor reset to $W_t$ exactly on $A$. Then

$$x_t=r_{t-1}^{-1}s_t,\qquad
r_t=\begin{cases}e,&s_t\in A,\\s_t,&s_t\notin A.\end{cases}$$

Here $r=P^{-1}W$ and $e$ is the group identity. Multiplication order matters if the group is noncommutative. Replacing a predecessor with the same residue preserves the next value. The frame labelling and the selection do not supply permission to reverse the group product.

For radix $B$, the additive group of residues modulo $B$ has $x_t=s_t-r_{t-1}\pmod B$. If $e\in A$, the number of future-distinct states is $B-|A|+1$. In decimal with resets at surfaces 0 and 5, surfaces 2,5,7 decode as 2,3,7. Delete the middle reset and the last value becomes 5. Retain it and its reset makes 7 available independently of the earlier 2. Changing which occurrences participate changes the required context.

**What if the original predecessor was not read?** In the group scene, let $R=(G\setminus A)\cup\{e\}$ if $A$ is nonempty, and $R=G$ otherwise. Away from the initialized first byte, for a fixed current surface $s$ the set of possible source values is exactly $\{r^{-1}s:r\in R\}$. Every such residue is attained by a preceding frame, and the group law makes the displayed map injective. Conversely if the actual source $x$ is known, the required predecessor residue is $s x^{-1}$; if that lies outside $R$ the two readings cannot belong to an admitted adjacent occurrence. Otherwise the admissible predecessor surfaces are the reset set together with $e$ for identity residue (including $e$ if not in the reset set), or just the known nonidentity residue when that residue is not in $A$. The actual bijective framing assigns the corresponding byte labels.

For the binary header the 241 residues give 241 distinct possible current values until the predecessor is read. This is distinct from the [four-lane terminal-state ambiguity](https://github.com/TheCosmicPattern/axioms/blob/main/relations/grammar_scripts_and_operator_dissolution.md): its lost predecessor lane gives 256 predecessor states, not the epoch format's particular reset ambiguity.

## Verify

```sh
make standalone
make examples
```

[The C example](../examples/epoch_stream_example.c) checks all 65,536 states and 256 next source bytes per state, inverse decoding, the one-byte state, all 65,536 adjacent frame combinations and every replacement of a predecessor. It reads a 65,536-byte stream in reverse position order without checkpoints. The original 16,065 substitution trials, deletion trials, cold entry and all-zero stream remain.

The one-in-sixteen reset rate applies to independent uniform byte input. All-zero input resets at every byte. No fixed reset spacing follows for other populations.

`epoch_lens_split()` separately compares a decomposition with a specified canonical reference. Its returned codeword difference is exact. It does not inspect or authenticate an encoded stream.

Apache-2.0. See [LICENSE](../LICENSE).
