/*
 * epoch_stream_example.c -- the smallest program that uses epoch_stream.h,
 * with checks for the relations in docs/epoch_stream.md.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o epoch_stream_example \
 *      examples/epoch_stream_example.c && ./epoch_stream_example
 *
 * Part 1 shows what the framing is for: every byte becomes one byte, the
 * stream comes back exactly, and decoding can start in the middle. Part 2
 * runs the edges: what a damaged, missing or patterned stream does. It exits
 * 0 only if every line holds.
 */
#include <stdio.h>
#include <string.h>

#include "epoch_stream.h"

enum { N = 65536 };

static uint64_t state = 0x9E3779B97F4A7C15ULL;
static uint8_t next_byte(void) {            /* xorshift64, fixed seed */
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return (uint8_t)(state >> 24);
}

static int line(int ok, const char *what) {
    printf("  %s  %s\n", ok ? "ok    " : "BROKEN", what);
    return ok;
}

static int weight8(uint8_t x) { int w = 0; while (x) { w += x & 1; x >>= 1; } return w; }

int main(void) {
    static uint8_t src[N], framed[N], back[N], hurt[N];
    epoch_state_t st;
    int all = 1;

    for (int i = 0; i < N; ++i) src[i] = next_byte();

    /* ---- Part 1 ---------------------------------------------------------- */
    epoch_init(&st);
    size_t pins = epoch_encode_buf(&st, src, framed, N);
    epoch_init(&st);
    size_t pins_back = epoch_decode_buf(&st, framed, back, N);
    printf("%d random bytes in, %d framed bytes out; %zu of them are pins (1 in %.1f)\n",
           N, N, pins, (double)N / (double)pins);
    all &= line(memcmp(src, back, N) == 0 && pins == pins_back,
                "the framed stream decodes to the source exactly, and the decoder sees the same pins");
    all &= line(pins > N / 16 - N / 64 && pins < N / 16 + N / 64,
                "on random bytes about one byte in sixteen is a pin");

    /* Exact aliasing and chunk boundaries are part of the buffer API. */
    memcpy(hurt, src, N);
    epoch_init(&st);
    size_t in_place_pins = epoch_encode_buf(&st, hurt, hurt, 1);
    in_place_pins += epoch_encode_buf(&st, hurt + 1, hurt + 1, N - 1);
    int in_place = in_place_pins == pins && memcmp(hurt, framed, N) == 0;
    epoch_init(&st);
    in_place_pins = epoch_decode_buf(&st, hurt, hurt, N - 1);
    epoch_state_t before_empty = st;
    in_place &= epoch_decode_buf(&st, NULL, NULL, 0) == 0 &&
                st.whole == before_empty.whole && st.pin == before_empty.pin;
    in_place_pins += epoch_decode_buf(&st, hurt + N - 1, hurt + N - 1, 1);
    all &= line(in_place && in_place_pins == pins && memcmp(hurt, src, N) == 0,
                "in-place chunks preserve every frame, decoded byte and pin count across an empty call");

    /* For every state and every source byte the framed byte is different:
     * one byte in, one byte out, nothing lost, at each step. */
    int bijective = 1;
    for (int whole = 0; whole < 256 && bijective; ++whole)
        for (int pin = 0; pin < 256 && bijective; ++pin) {
            uint8_t seen[256] = {0};
            for (int b = 0; b < 256; ++b) {
                epoch_state_t s = { (uint8_t)whole, (uint8_t)pin };
                epoch_state_t d = s;
                epoch_state_t compact = { (uint8_t)(whole ^ pin), 0 };
                uint8_t j, decoded, from_compact;
                epoch_encode_byte(&s, (uint8_t)b, &j);
                if (seen[j]++) bijective = 0;
                epoch_decode_byte(&d, j, &decoded);
                epoch_decode_byte(&compact, j, &from_compact);
                if (decoded != b || from_compact != b ||
                    d.whole != s.whole || d.pin != s.pin ||
                    (compact.whole ^ compact.pin) != (s.whole ^ s.pin)) bijective = 0;
            }
        }
    all &= line(bijective, "in each of the 65,536 states the 256 source bytes give 256 different framed bytes");

    /* Decoding from the middle, given the two bytes of state saved there. */
    const size_t cut = 40000;
    epoch_state_t saved;
    epoch_init(&st);
    epoch_encode_buf(&st, src, framed, cut);
    saved = st;
    epoch_encode_buf(&st, src + cut, framed + cut, N - cut);
    st = saved;
    epoch_decode_buf(&st, framed + cut, back, N - cut);
    all &= line(memcmp(src + cut, back, N - cut) == 0,
                "decoding from byte 40000 with the two saved state bytes returns the rest exactly");
    for (size_t i = N; i-- > 0;)
        back[i] = epoch_decode_from_previous(i ? framed[i-1] : 0u, framed[i]);
    all &= line(memcmp(src, back, N) == 0,
                "every byte read in reverse position order using its original predecessor, no checkpoints");

    /* Every previous and current frame, including pins and nonzero surfaces.
     * The old sequential decoder supplies an independent comparison. */
    int local = 1;
    uint8_t reachable[256] = {0};
    for (unsigned a = 0; a < 256; ++a) {
        epoch_state_t initial = {0,0};
        uint8_t discarded;
        epoch_decode_byte(&initial, (uint8_t)a, &discarded);
        uint8_t r = (uint8_t)(initial.whole ^ initial.pin);
        reachable[r] = 1;
        if (r != epoch_residue_after((uint8_t)a)) local = 0;
        for (unsigned b = 0; b < 256; ++b) {
            epoch_state_t next = initial;
            uint8_t expected;
            epoch_decode_byte(&next, (uint8_t)b, &expected);
            if (epoch_decode_from_previous((uint8_t)a, (uint8_t)b) != expected) local = 0;
        }
    }
    unsigned distinct = 0;
    for (unsigned r = 0; r < 256; ++r) distinct += reachable[r];
    all &= line(local && distinct == 241,
                "65536 adjacent frames agree; 241 future-distinct residues fit in one checkpoint byte");
    all &= line(epoch_decode_from_previous(0x00u,0x2Au) == 39u &&
                epoch_decode_from_previous(0x10u,0x2Au) == 39u &&
                epoch_decode_from_previous(0x01u,0x2Au) == 38u &&
                epoch_decode_from_previous(0x2Au,0x2Au) == 0u,
                "fixed frame 2A: reset at a nonzero surface, changed source and a zero source remain distinct");

    /* An omitted predecessor can be replaced exactly iff its residue agrees
     * with the newly adjacent predecessor. Check changing both participants. */
    int selection = 1;
    for (unsigned a = 0; a < 256; ++a) for (unsigned b = 0; b < 256; ++b) {
        uint8_t error = (uint8_t)(epoch_residue_after((uint8_t)a) ^ epoch_residue_after((uint8_t)b));
        uint8_t first = epoch_decode_from_previous((uint8_t)a, 0x87u);
        uint8_t second = epoch_decode_from_previous((uint8_t)b, 0x87u);
        if ((uint8_t)(first ^ second) != error ||
            ((first == second) != (error == 0))) selection = 0;
    }
    all &= line(selection,
                "changing a retained predecessor preserves the next source exactly when the residues agree");

    /* The tables: sixteen codewords, each with syndrome 0 and its index in the
     * top four bits; sixteen leaders, each the lightest byte with its syndrome. */
    int tables = 1;
    for (int i = 0; i < 16; ++i) {
        if (epoch_syndrome8(EPOCH_CODEWORDS8[i]) != 0 || (EPOCH_CODEWORDS8[i] >> 4) != i) tables = 0;
        if (epoch_syndrome8(EPOCH_LEADER8[i]) != i) tables = 0;
        for (int b = 0; b < 256; ++b)
            if (epoch_syndrome8((uint8_t)b) == i && weight8((uint8_t)b) < weight8(EPOCH_LEADER8[i])) tables = 0;
    }
    int codewords = 0, min_weight = 8;
    for (int b = 1; b < 256; ++b)
        if (epoch_syndrome8((uint8_t)b) == 0) { ++codewords; if (weight8((uint8_t)b) < min_weight) min_weight = weight8((uint8_t)b); }
    all &= line(tables && codewords == 15 && min_weight == 4,
                "16 codewords at distance 4, each with its index in its top four bits; 16 lightest leaders");

    /* The split: for every whole, delta and section, fwd ^ aft ^ un is the
     * whole and un is a codeword; the returned mask is zero only for section 0. */
    int split = 1;
    for (int whole = 0; whole < 256; ++whole)
        for (int delta = 0; delta < 256; ++delta)
            for (int sec = 0; sec < 16; ++sec) {
                uint8_t f, a, u;
                uint8_t mask = epoch_lens_split((uint8_t)whole, (uint8_t)delta, (uint8_t)sec, &f, &a, &u);
                uint8_t leader = EPOCH_LEADER8[epoch_syndrome8((uint8_t)delta)];
                /* Each section is the unique zero-syndrome byte with this high nibble. */
                if (epoch_syndrome8(mask) != 0 || (mask >> 4) != sec ||
                    a != (uint8_t)(leader ^ mask) || u != (uint8_t)(delta ^ a) ||
                    f != (uint8_t)(whole ^ delta)) split = 0;
            }
    all &= line(split,
                "all 1,048,576 decompositions return the named section's exact mask and all three specified bytes");

    /* ---- Part 2: the edges ------------------------------------------------ */
    /* One framed byte damaged in transit. Nothing flags it. How much of the
     * decoded stream is wrong? Every non-zero mask at 63 positions. */
    epoch_init(&st);
    epoch_encode_buf(&st, src, framed, N);
    int worst = 0, least = N, total_trials = 0;
    for (size_t pos = 1000; pos < N - 1000; pos += 1009)
        for (int mask = 1; mask < 256; ++mask) {
            memcpy(hurt, framed, N);
            hurt[pos] ^= (uint8_t)mask;
            epoch_init(&st);
            epoch_decode_buf(&st, hurt, back, N);
            int wrong = 0;
            for (int i = 0; i < N; ++i) wrong += back[i] != src[i];
            if (wrong > worst) worst = wrong;
            if (wrong < least) least = wrong;
            ++total_trials;
        }
    printf("one framed byte damaged, %d trials: between %d and %d decoded bytes wrong, and the decoder reports nothing\n",
           total_trials, least, worst);
    all &= line(least >= 1 && worst <= 2,
                "a damaged byte is neither corrected nor flagged; it spoils one or two decoded bytes and no more");

    /* One framed byte lost in transit. */
    int worst_drop = 0;
    for (size_t pos = 1000; pos < N - 1000; pos += 1009) {
        memcpy(hurt, framed, pos);
        memcpy(hurt + pos, framed + pos + 1, N - pos - 1);
        epoch_init(&st);
        epoch_decode_buf(&st, hurt, back, N - 1);
        int wrong = 0;
        for (size_t i = 0; i < pos; ++i) wrong += back[i] != src[i];
        for (size_t i = pos; i < (size_t)N - 1; ++i) wrong += back[i] != src[i + 1];
        if (wrong > worst_drop) worst_drop = wrong;
    }
    printf("one framed byte lost: at most %d decoded byte(s) wrong against the source with that byte removed\n", worst_drop);
    all &= line(worst_drop <= 1, "a lost byte spoils at most one decoded byte; the stream after it lines up again");

    /* Starting in the middle with no saved state at all. */
    epoch_init(&st);
    epoch_decode_buf(&st, framed + cut, back, N - cut);
    int wrong_cold = 0;
    for (size_t i = 0; i < (size_t)N - cut; ++i) wrong_cold += back[i] != src[cut + i];
    printf("decoding from byte %zu with no saved state: %d decoded byte(s) wrong\n", cut, wrong_cold);
    all &= line(wrong_cold <= 1 && back[1] == src[cut + 1],
                "without the saved state only the first decoded byte can be wrong; the saved state is what makes it right");

    /* The one-in-sixteen figure is for random input. */
    static uint8_t zeros[4096];
    epoch_init(&st);
    size_t pins_zero = epoch_encode_buf(&st, zeros, back, sizeof zeros);
    all &= line(pins_zero == sizeof zeros, "all-zero input pins at every byte: the pin rate depends on the input");

    printf("%s\n", all ? "PASS  every line above holds."
                       : "FAIL  a line above is BROKEN.");
    return all ? 0 : 1;
}
