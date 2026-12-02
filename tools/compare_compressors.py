#!/usr/bin/env python3
"""Compare the 13-bit row winding with zlib and lzma on a checkpoint's weights.

    python3 tools/compare_compressors.py model.safetensors [more shards ...]

Standard library only. It reads the 2D bfloat16 tensors of the files, as
`bf16wind inspect` does, and prints for the same bytes:

  - the winding's size: one byte per row plus 13 bits per weight, rounded up
    to a byte per row; a row whose exponents span more than 31 is counted at
    its raw size, since the format does not hold it;
  - zlib at level 9 and lzma at its default preset, each over all the tensors'
    bytes joined in file order, as an archive would hold them.

zlib and lzma give up random access to a row: reading row r means
decompressing what comes before it. The winding keeps row r at r times a fixed
stride. That is the trade the front page describes, and this script measures
only the size half of it.
"""
import json
import lzma
import struct
import sys
import zlib


def tensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100_000_000:
            raise SystemExit(f"{path}: header length {n} is not plausible")
        header = json.loads(f.read(n))
        base = 8 + n
        f.seek(0, 2)
        size = f.tell()
        for name, t in header.items():
            if name == "__metadata__" or t.get("dtype") != "BF16" or len(t.get("shape", ())) != 2:
                continue
            rows, cols = t["shape"]
            a, b = t["data_offsets"]
            if not (0 <= a <= b and base + b <= size and b - a == rows * cols * 2):
                print(f"skipped {name}: byte range not as declared", file=sys.stderr)
                continue
            f.seek(base + a)
            yield name, rows, cols, f.read(b - a)


def wind13_bytes(data, rows, cols):
    stride = 1 + (13 * cols + 7) // 8
    total = 0
    words = memoryview(data).cast("H")
    for r in range(rows):
        row = words[r * cols:(r + 1) * cols]
        exps = [(w >> 7) & 0xFF for w in row]
        total += stride if max(exps) - min(exps) <= 31 else 2 * cols
    return total


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    weights = 0
    wind = 0
    joined = bytearray()
    count = 0
    for path in argv:
        for _name, rows, cols, data in tensors(path):
            count += 1
            weights += rows * cols
            wind += wind13_bytes(data, rows, cols)
            joined += data
    if not weights:
        print("no 2D bfloat16 tensors found")
        return 1
    z = len(zlib.compress(bytes(joined), 9))
    x = len(lzma.compress(bytes(joined)))
    bpw = lambda n: 8.0 * n / weights
    print(f"2D bfloat16 tensors: {count}, {weights:,} weights, {len(joined):,} bytes raw (16.0000 bits per weight)")
    print(f"  bf16_wind13 : {wind:>13,} bytes  {bpw(wind):.4f} bits per weight  row r at r x stride")
    print(f"  zlib -9     : {z:>13,} bytes  {bpw(z):.4f} bits per weight  sequential only")
    print(f"  lzma        : {x:>13,} bytes  {bpw(x):.4f} bits per weight  sequential only")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
