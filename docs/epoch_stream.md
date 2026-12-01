# `epoch_stream.h` — frame a byte stream so it can be entered anywhere, at no cost in size

One C99 file with `<stddef.h>` and `<stdint.h>` only: no library calls, no floating point, no multiply or divide. It is **not error correction**, and says so in its first comment: one byte in gives one byte out, so there is no redundancy to correct with. What it buys is that a stream framed this way can be decoded from the middle, and that damage to it stays local. This page shows exactly how local.

Everything this page says about the header's behaviour is a line printed by [`examples/epoch_stream_example.c`](../examples/epoch_stream_example.c), which `make examples` builds and runs, and which exits non-zero if any line stops holding.

## What it does

It keeps two bytes of state: the XOR of every byte seen so far (`whole`), and the value `whole` had the last time a pin occurred (`pin`). For each source byte it takes `whole ^ pin`, splits that byte by the extended Hamming code of length 8 into the nearest codeword and what is left over, and emits one byte holding the codeword's four data bits and the four-bit syndrome of the leftover. When the leftover is nothing — the byte *is* a codeword, which sixteen of the 256 byte values are — that step is a **pin**, and `pin` is moved up to `whole`.

Three things follow.

- **Nothing is added and nothing is lost.** In every state, the 256 possible source bytes give 256 different framed bytes. The stream is the same length and decodes exactly.
- **You can start in the middle.** With the two state bytes saved at some point, decoding from that point returns the rest exactly. Without them, decoding from that point returns everything but the first byte.
- **Damage does not spread.** A framed byte changed in transit spoils one or two decoded bytes. A framed byte lost spoils at most one. Everything after lines up again.

## Try it

```bash
make examples
```

or, by hand,

```bash
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o epoch_stream_example examples/epoch_stream_example.c && ./epoch_stream_example
```

It needs no input file. It prints:

```text
65536 random bytes in, 65536 framed bytes out; 4206 of them are pins (1 in 15.6)
  ok      the framed stream decodes to the source exactly, and the decoder sees the same pins
  ok      on random bytes about one byte in sixteen is a pin
  ok      in each of the 65,536 states the 256 source bytes give 256 different framed bytes
  ok      decoding from byte 40000 with the two saved state bytes returns the rest exactly
  ok      16 codewords at distance 4, each with its index in its top four bits; 16 lightest leaders
  ok      fwd ^ aft ^ un = whole in all 1,048,576 cases; each of the 15 non-zero sections is reported
one framed byte damaged, 16065 trials: between 1 and 2 decoded bytes wrong, and the decoder reports nothing
  ok      a damaged byte is neither corrected nor flagged; it spoils one or two decoded bytes and no more
one framed byte lost: at most 1 decoded byte(s) wrong against the source with that byte removed
  ok      a lost byte spoils at most one decoded byte; the stream after it lines up again
decoding from byte 40000 with no saved state: 1 decoded byte(s) wrong
  ok      without the saved state only the first decoded byte can be wrong; the saved state is what makes it right
  ok      all-zero input pins at every byte: the pin rate depends on the input
PASS  every line above holds.
```

## Use it

```c
#include "epoch_stream.h"

epoch_state_t st;
epoch_init(&st);
size_t pins = epoch_encode_buf(&st, src, framed, n);     /* n bytes in, n bytes out */

epoch_init(&st);
epoch_decode_buf(&st, framed, back, n);                  /* back equals src */
```

To enter a stream at byte `k`, keep a copy of the two-byte `epoch_state_t` as it stood after encoding `k` bytes, and decode from `framed + k` starting from that copy. The byte-at-a-time forms, `epoch_encode_byte()` and `epoch_decode_byte()`, return 1 on a pin.

`epoch_lens_split()` is a separate small tool: it splits a byte three ways so that the three parts XOR back to the whole and one of them is a codeword, and it reports when the split was taken against a shifted reference.

## The edges

Each row is a line of the run above.

| | what happens | what that asks of the caller |
| :--- | :--- | :--- |
| **A damaged byte** | It is **not corrected and not flagged**. In 16,065 trials — every non-zero change to one byte, at 63 positions — between one and two decoded bytes came back wrong and the decoder reported nothing. | If you need to know that the stream was damaged, carry a checksum beside it. This header does not provide one. |
| **A lost byte** | The decoded stream is one byte short and at most one byte of it is wrong; the rest lines up. | Length is not protected. A lost byte is seen only as a shorter stream. |
| **Starting with no saved state** | Only the first decoded byte is wrong. | Save the two state bytes at each place you mean to enter, or accept one wrong byte there. |
| **Pin rate depends on the input** | About one byte in sixteen on random bytes (4,206 in 65,536). On all-zero input, every byte is a pin. | Do not rely on pins arriving at a given spacing. They mark where the running XOR lines up with a codeword, which the data decides. |
| **Not a cipher, not a compressor** | The framed stream is the same length as the source and is decoded by anyone with this header. | — |

## What else is checked

`make verify` runs this header's part of the suite in [`src/bf16wind.c`](../src/bf16wind.c): an encode and decode of a model file's first bytes compared exactly, the pin count, and the split under shifted sections.

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
