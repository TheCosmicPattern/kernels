#!/usr/bin/env python3
"""Compare the 13-bit row winding with zlib and lzma on a checkpoint's weights.

    python3 tools/compare_compressors.py model.safetensors [more shards ...]

Standard library only. It reads the 2D bfloat16 tensors of the files, as
`bf16wind inspect` does, and prints for the same bytes:

  - the winding's size: one byte per row plus 13 bits per weight, rounded up
    to a byte per row; a row whose exponents span more than 31 is counted at
    its raw size, since the format does not hold it;
  - zlib at level 9 and lzma at its default preset, over the same tensors
    in command-line shard order and JSON header order within each shard. Each
    compressor holds one stream open across all tensors. Tensor data is read
    whole, but the comparison needs no second buffer holding the entire checkpoint.

These compressed streams have no row index. This script compares size.
A fully packable tensor has a fixed row stride. For mixed rows, the reported
total counts payload bytes only. It includes no format tags or row index.
"""
import json
import lzma
import struct
import sys
import zlib


def tensors(path):
    with open(path, "rb") as f:
        length = f.read(8)
        if len(length) != 8:
            raise ValueError(f"{path}: missing header length")
        n = struct.unpack("<Q", length)[0]
        if n == 0 or n > 100_000_000:
            raise SystemExit(f"{path}: header length {n} is not plausible")
        raw_header = f.read(n)
        if len(raw_header) != n:
            raise ValueError(f"{path}: truncated header")
        header = json.loads(raw_header)
        if not isinstance(header, dict):
            raise ValueError(f"{path}: header must be an object")
        base = 8 + n
        f.seek(0, 2)
        size = f.tell()
        for name, t in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(t, dict):
                raise ValueError(f"{path}: {name} is not a tensor object")
            if t.get("dtype") != "BF16":
                continue
            shape = t.get("shape")
            if not isinstance(shape, list) or any(type(v) is not int or v < 0 for v in shape):
                raise ValueError(f"{path}: {name} has invalid shape")
            if len(shape) != 2:
                continue
            rows, cols = shape
            offsets = t.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(v) is not int or v < 0 for v in offsets):
                raise ValueError(f"{path}: {name} has invalid dimensions or offsets")
            a, b = offsets
            if not (0 <= a <= b and base + b <= size and b - a == rows * cols * 2):
                raise ValueError(f"{path}: {name}: byte range not as declared")
            f.seek(base + a)
            data = f.read(b-a)
            if len(data) != b-a:
                raise ValueError(f"{path}: {name} was truncated during reading")
            yield name, rows, cols, data


def wind13_storage(data, rows, cols):
    if cols == 0:
        return rows, 0  # One base byte for each zero-width row.
    stride = 1 + (13 * cols + 7) // 8
    raw_rows = 0
    for r in range(rows):
        row = memoryview(data)[2*r*cols:2*(r+1)*cols]
        exps = [(w >> 7) & 0xFF for (w,) in struct.iter_unpack("<H", row)]
        if exps and max(exps) - min(exps) > 31:
            raw_rows += 1
    return (rows - raw_rows) * stride + raw_rows * 2 * cols, raw_rows


def wind13_bytes(data, rows, cols):
    return wind13_storage(data, rows, cols)[0]


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    weights = 0
    wind = 0
    raw_rows = 0
    raw_bytes = z = x = 0
    deflate = zlib.compressobj(9)
    xz = lzma.LZMACompressor()
    count = 0
    for path in argv:
        for _name, rows, cols, data in tensors(path):
            count += 1
            weights += rows * cols
            payload, refused = wind13_storage(data, rows, cols)
            wind += payload
            raw_rows += refused
            raw_bytes += len(data)
            z += len(deflate.compress(data))
            x += len(xz.compress(data))
    if not count:
        print("no 2D bfloat16 tensors found")
        return 1
    z += len(deflate.flush())
    x += len(xz.flush())
    def rate(n):
        return f"{8 * n / weights:.4f} bits per weight" if weights else "bits per weight undefined: no weights"

    print(f"2D bfloat16 tensors: {count}, {weights:,} weights, {raw_bytes:,} bytes raw ({rate(raw_bytes)})")
    layout = (f"{raw_rows} row(s) counted raw; excludes tags and index"
              if raw_rows else "all rows fit; fixed stride within each tensor")
    print(f"  bf16_wind13 : {wind:>13,} bytes  {rate(wind)}  {layout}")
    print(f"  zlib -9     : {z:>13,} bytes  {rate(z)}  sequential only")
    print(f"  lzma        : {x:>13,} bytes  {rate(x)}  sequential only")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
