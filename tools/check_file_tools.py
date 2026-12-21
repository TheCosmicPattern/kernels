#!/usr/bin/env python3
"""Exercise the shipped executables on complete and malformed small files."""
import importlib.util
import json
import lzma
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare", ROOT / "tools/compare_compressors.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def tensor_file(path, header, data=b""):
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


class FileTools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.model = self.base / "model.safetensors"
        self.inputs = self.base / "input.f32"
        self.words = (0x3F80, 0x3F80, 0x3F00, 0x3E80, 0xBF80, 0x3F80, 0xBE80)
        tensor_file(self.model, {
            "__metadata__": {"note": "lm_head.weight"},
            "other": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]},
            "lm_head.weight": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [2, 14]},
        }, struct.pack("<7H", *self.words))
        self.inputs.write_bytes(struct.pack("<6f", 1, 2, 3, -2, 1, 0.5))

    def run_tool(self, name, *args, success=True):
        result = subprocess.run([str(ROOT / name), *map(str, args)],
                                capture_output=True, text=True, timeout=30, cwd=self.base)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn("[PASS]", result.stdout)
        return result.stdout + result.stderr

    def test_named_matrix_and_inspection(self):
        out = self.run_tool("bf16wind", "inspect", self.model)
        self.assertIn("tensors : 2", out)
        self.assertIn("3, of 7 weights", out)
        self.assertIn("bit errors          : 0", out)
        for tool in ("measure_argmax", "measure_tier_gemv"):
            with self.subTest(tool=tool):
                self.assertIn("2 x 3", self.run_tool(tool, self.model, self.inputs))
        self.assertIn("2 x 3", self.run_tool("bf16wind", "verify", self.model))
        self.assertIn("Usage:", self.run_tool("bf16wind", "verify", self.model,
                                              self.base / "second.safetensors", success=False))

    def test_measurement_arguments(self):
        args = (self.model, self.inputs)
        for options in (("1",), ("1junk", "2"), ("1", "2", "extra"), ("--unknown",)):
            self.assertIn("usage:", self.run_tool("measure_argmax", *args, *options, success=False))
        for options in (("0", "2"), ("2", "1"), ("1", "3")):
            self.assertIn("matrix width (3)", self.run_tool("measure_argmax", *args, *options, success=False))
        self.assertIn("2 of 2", self.run_tool("measure_argmax", *args, "+1", "2"))
        unchecked = self.run_tool("measure_argmax", *args, "1", "2", "--no-full")
        self.assertIn("all-row verification skipped (--no-full)", unchecked)
        self.assertNotIn("answers equal", unchecked)
        for options in (("",), ("3oops",), ("-1",), ("9"*40,), ("3", "extra")):
            self.assertIn("usage:", self.run_tool("measure_tier_gemv", *args, *options, success=False))
        self.assertIn("min_tiers=0", self.run_tool("measure_tier_gemv", *args, "0"))

    def test_tied_scores_report_extra_work(self):
        header = {"lm_head.weight": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}}
        tensor_file(self.model, header, struct.pack("<6H", *([0x3F80] * 6)))
        self.inputs.write_bytes(struct.pack("<3f", 1, 2, 3))
        out = self.run_tool("measure_argmax", self.model, self.inputs)
        self.assertIn("300.00% of the full product (200.00% extra)", out)
        self.assertIn("over all 2 rows: 1 of 1", out)

    def test_mixed_row_compression_report(self):
        header = {"weights": {"dtype": "BF16", "shape": [3, 8], "data_offsets": [0, 48]}}
        for middle, size, layout in (
            ([0x3F80] * 8, 42, "all rows fit; fixed stride"),
            ([0, 0x3F80] * 4, 44, "1 row(s) counted raw; excludes tags and index"),
        ):
            with self.subTest(layout=layout):
                words = [0x3F80] * 8 + middle + [0xBF80] * 8
                tensor_file(self.model, header, struct.pack("<24H", *words))
                output = subprocess.check_output(
                    [sys.executable, str(ROOT / "tools/compare_compressors.py"), str(self.model)],
                    text=True,
                )
                line = next(line for line in output.splitlines() if "bf16_wind13" in line)
                self.assertIn(f"{size} bytes", line)
                self.assertIn(layout, line)

                raw, packed, restored = (self.base / s for s in ("raw", "packed", "restored"))
                raw.write_bytes(struct.pack("<24H", *words))
                inspection = self.run_tool("bf16wind", "inspect", self.model)
                self.assertIn(f"48 / {size} (", inspection)
                if size == 42:
                    self.run_tool("bf16wind", "pack", raw, packed, 3, 8)
                    self.assertEqual(len(packed.read_bytes()), 42)
                    self.run_tool("bf16wind", "unpack", packed, restored, 3, 8)
                    self.assertEqual(restored.read_bytes(), raw.read_bytes())
                else:
                    self.assertIn("packed rows plus raw rows", inspection)
                    packed.write_bytes(b"existing destination")
                    refused = self.run_tool("bf16wind", "pack", raw, packed, 3, 8, success=False)
                    self.assertIn("row 1 exceeds exponent span 31", refused)
                    self.assertEqual(packed.read_bytes(), b"existing destination")

    def test_incomplete_input_is_refused(self):
        self.inputs.write_bytes(self.inputs.read_bytes() + b"x")
        for tool in ("measure_argmax", "measure_tier_gemv"):
            with self.subTest(tool=tool):
                self.run_tool(tool, self.model, self.inputs, success=False)

    def test_compression_comparison_requires_every_selected_tensor(self):
        good = {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]}
        for bad in (dict(good, data_offsets=[2, 4]), dict(good, shape=None),
                    dict(good, data_offsets=[0])):
            with self.subTest(bad=bad):
                tensor_file(self.model, {"complete": good, "unread": bad}, b"\x80\x3f")
                result = subprocess.run(
                    [sys.executable, str(ROOT / "tools/compare_compressors.py"), self.model],
                    capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("unread", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.run_tool("bf16wind", "inspect", self.model, success=False)

    def test_compression_across_shard_boundaries(self):
        other = self.base / "second.safetensors"
        first = bytes(range(40)) * 10
        second = bytes(range(20)) * 10 + b"Y" * 40
        for path, data in ((self.model, first), (other, second)):
            tensor_file(path, {"weights": {"dtype": "BF16", "shape": [1, len(data) // 2],
                                           "data_offsets": [0, len(data)]}}, data)
        for paths, stream in (((self.model, other), first + second), ((other, self.model), second + first)):
            out = subprocess.check_output([sys.executable, str(ROOT / "tools/compare_compressors.py"),
                                           *paths], text=True)
            self.assertIn("2D bfloat16 tensors: 2, 320 weights, 640 bytes raw", out)
            self.assertRegex(out, rf"zlib -9\s+:\s+{len(zlib.compress(stream, 9))} bytes")
            self.assertRegex(out, rf"lzma\s+:\s+{len(lzma.compress(stream))} bytes")

    def test_metadata_is_not_a_tensor_name(self):
        tensor_file(self.model, {
            "__metadata__": {"note": "lm_head.weight"},
            "other": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]},
        }, b"\x80\x3f")
        for tool in ("measure_argmax", "measure_tier_gemv"):
            self.run_tool(tool, self.model, self.inputs, success=False)
        self.run_tool("bf16wind", "verify", self.model, success=False)

    def test_overflow_and_missing_shape_are_refused(self):
        for shape in ([1 << 63, 2], None):
            entry = {"dtype": "BF16", "data_offsets": [0, 0]}
            if shape is not None:
                entry["shape"] = shape
            tensor_file(self.model, {"lm_head.weight": entry})
            with self.subTest(shape=shape):
                self.run_tool("bf16wind", "inspect", self.model, success=False)

    def test_empty_dimension(self):
        for shape in ([3, 0], [0, 3]):
            with self.subTest(shape=shape):
                tensor_file(self.model, {"empty": {
                    "dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}})
                report = self.run_tool("bf16wind", "inspect", self.model)
                self.assertIn(f"{shape[0]}, of 0 weights", report)
                self.assertIn(f"0 / {shape[0]} (bits per weight undefined", report)
                self.run_tool("measure_safetensors_locate", self.model)
                comparison = subprocess.check_output(
                    [sys.executable, str(ROOT / "tools/compare_compressors.py"), str(self.model)], text=True)
                self.assertIn("2D bfloat16 tensors: 1, 0 weights", comparison)
                winding = next(line for line in comparison.splitlines() if "bf16_wind13" in line)
                self.assertIn(f"{shape[0]} bytes  bits per weight undefined", winding)

    def test_only_missing_default_permits_generated_weights(self):
        self.assertIn("deterministic fallback", self.run_tool("bf16wind", "verify"))
        default = self.base / "models/SmolLM2-135M-Instruct/model.safetensors"
        default.parent.mkdir(parents=True)
        default.write_bytes(b"invalid")
        self.run_tool("bf16wind", "verify", success=False)

    def test_long_tensor_name_and_empty_data(self):
        tensor_file(self.model, {})
        empty = self.run_tool("measure_safetensors_locate", self.model)
        self.assertIn("no tensors to compare", empty)
        self.assertIn("undefined (no tensors)", empty)
        self.assertNotIn("ns/tensor", empty)
        tensor_file(self.model, {"x" * 300: {
            "dtype": "BF16", "shape": [0], "data_offsets": [0, 0]}})
        one = self.run_tool("measure_safetensors_locate", self.model)
        self.assertIn("yes, for every tensor", one)
        self.assertNotIn("no tensors", one)
        tensor_file(self.model, {}, b"unclaimed")
        self.run_tool("measure_safetensors_locate", self.model, success=False)

    def test_little_endian_compression_input(self):
        entries = list(compare.tensors(self.model))
        self.assertEqual([e[:3] for e in entries],
                         [("other", 1, 1), ("lm_head.weight", 2, 3)])
        self.assertEqual(compare.wind13_bytes(entries[0][3], 1, 1), 3)
        self.assertEqual(compare.wind13_bytes(entries[1][3], 2, 3), 12)
        self.model.write_bytes(b"\x01")
        with self.assertRaises(ValueError):
            list(compare.tensors(self.model))

    def test_pack_roundtrip_and_dimensions(self):
        raw, packed, restored = [self.base / n for n in ("raw", "packed", "restored")]
        original = struct.pack("<6H", *self.words[1:])
        raw.write_bytes(original)
        self.run_tool("bf16wind", "pack", raw, packed, 2, 3)
        self.assertEqual(packed.stat().st_size, 12)
        self.run_tool("bf16wind", "unpack", packed, restored, 2, 3)
        self.assertEqual(restored.read_bytes(), original)
        for rows, cols in (("0", "3"), ("-1", "3"), ("2", "3x"),
                           ("2", str(1 << 100)), ("1", "3")):
            with self.subTest(rows=rows, cols=cols):
                self.run_tool("bf16wind", "pack", raw, packed, rows, cols, success=False)
        self.assertEqual(raw.read_bytes(), original)
        self.run_tool("bf16wind", "pack", raw, raw, 2, 3, success=False)
        self.assertEqual(raw.read_bytes(), original)
        if Path("/dev/full").exists():
            self.run_tool("bf16wind", "pack", raw, "/dev/full", 2, 3, success=False)

    def test_span_refusal_preserves_destination(self):
        raw, packed = self.base / "raw", self.base / "packed"
        raw.write_bytes(struct.pack("<2H", 0x0080, 0x6480))
        packed.write_bytes(b"keep")
        self.run_tool("bf16wind", "pack", raw, packed, 1, 2, success=False)
        self.assertEqual(packed.read_bytes(), b"keep")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "optional NumPy generator")
    def test_hidden_states_on_a_synthetic_layer(self):
        config = {"num_hidden_layers": 1, "hidden_size": 2,
                  "num_attention_heads": 1, "num_key_value_heads": 1,
                  "rms_norm_eps": 1e-5, "rope_theta": 10000}
        (self.base / "config.json").write_text(json.dumps(config))
        header, data = {}, bytearray()

        def add(name, shape, words):
            begin = len(data)
            data.extend(struct.pack("<" + "H"*len(words), *words))
            header[name] = {"dtype": "BF16", "shape": shape,
                            "data_offsets": [begin, len(data)]}

        # Two query embeddings differ. Zero projections leave both unchanged
        # through this layer, so final RMS normalization has a direct oracle.
        add("model.embed_tokens.weight", [1002, 2],
            [0]*2000 + [0x3F80, 0xBF80, 0x4000, 0xC000])
        for name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            add("model.layers.0." + name, [2], [0x3F80]*2)
        for name in ("self_attn.q_proj.weight", "self_attn.k_proj.weight",
                     "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                     "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            add("model.layers.0." + name, [2, 2], [0]*4)
        add("model.norm.weight", [2], [0x3F80]*2)
        tensor_file(self.base / "model.safetensors", header, data)
        output = self.base / "hidden.f32"
        run = subprocess.run(
            [sys.executable, str(ROOT / "tools/hidden_states.py"),
             str(self.base), str(output), "2"], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        actual = struct.unpack("<4f", output.read_bytes())
        expected = (1/math.sqrt(1+1e-5), -1/math.sqrt(1+1e-5),
                    2/math.sqrt(4+1e-5), -2/math.sqrt(4+1e-5))
        for a, e in zip(actual, expected):
            self.assertAlmostEqual(a, e, delta=2e-7)
        unused = self.base / "extra-argument.f32"
        wrong = subprocess.run([sys.executable, str(ROOT / "tools/hidden_states.py"),
                                str(self.base), str(unused), "2", "unexpected"],
                               capture_output=True, text=True, timeout=30)
        self.assertEqual(wrong.returncode, 2, wrong.stdout + wrong.stderr)
        self.assertFalse(unused.exists())

        # Orthogonal embeddings and identity attention projections make each
        # token's score against the earlier key directly calculable.
        embed = header["model.embed_tokens.weight"]["data_offsets"][1]
        data[embed-8:embed] = struct.pack("<4H", 0x3F80, 0, 0, 0x3F80)
        for proj in ("q", "k", "v", "o"):
            start, end = header[f"model.layers.0.self_attn.{proj}_proj.weight"]["data_offsets"]
            data[start:end] = struct.pack("<4H", 0x3F80, 0, 0, 0x3F80)
        tensor_file(self.model, header, data)
        args = [sys.executable, str(ROOT / "tools/hidden_states.py"),
                str(self.base), str(output), "2"]
        amplitude = 1 / math.sqrt(0.5 + config["rms_norm_eps"])
        score = amplitude**2 / math.sqrt(2)
        for scaling, angle in ((None, 1), ({"rope_type": "linear", "factor": 2}, 0.5),
                               ({"type": "linear", "factor": 4}, 0.25)):
            with self.subTest(scaling=scaling):
                config["rope_scaling"] = scaling
                (self.base / "config.json").write_text(json.dumps(config))
                subprocess.run(args, check=True, capture_output=True, timeout=30)
                earlier = 1 / (1 + math.exp(score * (1 + math.sin(angle))))
                second = (amplitude * earlier, 1 + amplitude * (1 - earlier))
                expected = []
                for row in ((1 + amplitude, 0), second):
                    norm = math.sqrt(sum(x*x for x in row)/2 + config["rms_norm_eps"])
                    expected.extend(x / norm for x in row)
                for value, reference in zip(struct.unpack("<4f", output.read_bytes()), expected):
                    self.assertAlmostEqual(value, reference, delta=3e-7)

        for option in ({"rope_scaling": {"rope_type": "dynamic", "factor": 2}},
                       {"rope_scaling": {"type": "linear", "factor": 0}},
                       {"rope_interleaved": True}):
            with self.subTest(option=option):
                settings = dict(config, rope_scaling=None)
                settings.update(option)
                (self.base / "config.json").write_text(json.dumps(settings))
                output.write_bytes(b"existing measurement")
                result = subprocess.run(args, capture_output=True, text=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("rotary", result.stderr)
                self.assertEqual(output.read_bytes(), b"existing measurement")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
