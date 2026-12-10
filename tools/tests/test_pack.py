"""Tests for the bundle layout, packer, manifest, and verifier.

Synthetic GGUF shards are generated in-test with a small writer that
is independent of the pack code.  The tiny model has block_count=3
(two trunk layers, one prediction layer), 4 experts per layer, and a
130-row PLE table.
"""

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

from tools.q4m.gguf_reader import GGUFError
from tools.q4m.layout import (
    PAGE_SIZE,
    RECORD_FORMAT,
    RECORD_SIZE,
    PackError,
    TensorClass,
    build_plan,
    classify_tensor,
    engine_quant_value,
    parse_layer,
    ple_row_offset,
    unpack_record,
)
from tools.q4m.manifest import read_manifest, write_manifest
from tools.q4m.pack import pack, verify
from tools.q4m.quant_types import QUANT_TYPES, quant_block_size

UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)


def pack_string(s):
    raw = s.encode("utf-8") if isinstance(s, str) else s
    return struct.pack("<Q", len(raw)) + raw


def pack_value(type_id, value):
    if type_id == STRING:
        return struct.pack("<I", STRING) + pack_string(value)
    if type_id == ARRAY:
        elem_type, values = value
        out = struct.pack("<I", ARRAY) + struct.pack("<I", elem_type) + struct.pack("<Q", len(values))
        if elem_type == STRING:
            for v in values:
                out += pack_string(v)
        else:
            code = {UINT8: "B", INT8: "b", UINT16: "H", INT16: "h", UINT32: "I",
                    INT32: "i", FLOAT32: "f", BOOL: "?", UINT64: "Q", INT64: "q", FLOAT64: "d"}[elem_type]
            out += struct.pack(f"<{len(values)}{code}", *values) if values else b""
        return out
    code = {UINT8: "B", INT8: "b", UINT16: "H", INT16: "h", UINT32: "I",
            INT32: "i", FLOAT32: "f", BOOL: "?", UINT64: "Q", INT64: "q", FLOAT64: "d"}[type_id]
    return struct.pack("<I", type_id) + struct.pack(f"<{code}", value)


def tensor_bytes(dims, quant_name_str):
    """Payload length for stored dims under a quant, from first principles."""
    n = 1
    for d in dims:
        n *= d
    elems, nbytes = quant_block_size(quant_name_str)
    assert n % elems == 0, (dims, quant_name_str)
    return n // elems * nbytes


def pattern(nbytes, seed):
    return bytes(((i * 37 + seed * 11 + 5) & 0xFF) for i in range(nbytes))


class Spec:
    """One synthetic tensor: name, stored dims, quant name, payload."""

    def __init__(self, name, dims, quant):
        self.name = name
        self.dims = tuple(dims)
        self.quant = quant
        self.payload = pattern(tensor_bytes(self.dims, quant), len(name) + len(dims))


def write_gguf(path, metadata, specs, alignment=8):
    """Write a GGUF file whose tensor payloads are the spec payloads."""
    offsets = []
    cursor = 0
    for spec in specs:
        offsets.append(cursor)
        cursor += len(spec.payload)
        cursor = ((cursor + alignment - 1) // alignment) * alignment

    def header():
        out = b"GGUF" + struct.pack("<I", 3)
        out += struct.pack("<Q", len(specs)) + struct.pack("<Q", len(metadata))
        for key, type_id, value in metadata:
            out += pack_string(key) + pack_value(type_id, value)
        for spec, rel in zip(specs, offsets):
            out += pack_string(spec.name)
            out += struct.pack("<I", len(spec.dims))
            for d in spec.dims:
                out += struct.pack("<Q", d)
            out += struct.pack("<I", QUANT_TYPES[spec.quant])
            out += struct.pack("<Q", rel)
        out += b"\x00" * ((-len(out)) % alignment)
        return out

    blob = bytearray(header())
    assert len(blob) % alignment == 0
    for spec, rel in zip(specs, offsets):
        if len(blob) < len(header()) + rel:  # header length fixed across builds
            blob += b"\x00" * (len(header()) + rel - len(blob))
        blob[len(header()) + rel: len(header()) + rel] = spec.payload
    Path(path).write_bytes(bytes(blob))
    return specs


def tiny_metadata(split_no):
    return [
        ("general.alignment", UINT32, 8),
        ("general.architecture", STRING, "tinyarch"),
        ("general.name", STRING, "tiny-model"),
        ("tinyarch.block_count", UINT32, 3),
        ("tinyarch.attention.head_count", UINT32, 4),
        ("tinyarch.attention.head_count_kv", UINT32, 2),
        ("tinyarch.attention.key_length", UINT32, 16),
        ("tinyarch.expert_count", UINT32, 4),
        ("tinyarch.expert_used_count", UINT32, 2),
        ("tinyarch.attention.recurrent_layers", ARRAY, (BOOL, [True, False, True])),
        ("tinyarch.nextn_predict_layers", UINT32, 1),
        ("tokenizer.ggml.tokens", ARRAY, (STRING, ["a", "b", "c"])),
        ("split.no", UINT16, split_no),
        ("split.count", UINT16, 2),
    ]


def expert_specs(layer, quant="Q8_0"):
    # Stored dims are innermost-first.  Shape (4, 64, 32) for gate/up:
    # 4 experts, each a 64x32 slice divisible by the 32-elem blocks.
    return [
        Spec(f"blk.{layer}.ffn_gate_exps.weight", (32, 64, 4), quant),
        Spec(f"blk.{layer}.ffn_up_exps.weight", (32, 64, 4), quant),
        Spec(f"blk.{layer}.ffn_down_exps.weight", (64, 32, 4), quant),
    ]


def shard1_specs():
    specs = [
        Spec("token_embd.weight", (32, 16), "Q8_0"),            # shape (16,32), 544 B
        Spec("output.weight", (32, 8), "Q8_0"),                 # 272 B
        Spec("blk.0.ffn_gate_shexp.weight", (32, 16), "Q8_0"), # shared expert
        Spec("blk.0.ffn_gate_inp.weight", (32, 4), "F32"),      # router
        Spec("blk.0.hc_attn_norm.weight", (32,), "F32"),        # HC norm
        Spec("blk.0.rope_freqs.weight", (16,), "F32"),          # rope constants
        Spec("blk.1.ple_key.weight", (32, 64), "BF16"),         # layer-local PLE proj
    ]
    specs += expert_specs(0)
    specs += expert_specs(1)
    # Prediction block (layer 2 = last): stacked experts stored whole.
    specs += expert_specs(2)
    specs.append(Spec("blk.2.nextn.eh_proj.weight", (32, 32), "Q8_0"))
    return specs


def shard2_specs():
    # 130 rows x 128 IQ4_NL elems = 72 B/row, 9360 B total.
    return [Spec("per_layer_token_embd.weight", (128, 130), "IQ4_NL")]


def align(value, alignment=PAGE_SIZE):
    return ((value + alignment - 1) // alignment) * alignment


class TinyBundleMixin:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.specs1 = shard1_specs()
        self.specs2 = shard2_specs()
        self.shard1 = self.dir / "tiny-00001-of-00002.gguf"
        self.shard2 = self.dir / "tiny-00002-of-00002.gguf"
        write_gguf(self.shard1, tiny_metadata(0), self.specs1)
        write_gguf(self.shard2, tiny_metadata(1), self.specs2)
        self.shards = [str(self.shard1), str(self.shard2)]
        self.out = self.dir / "bundle"


class TestClassify(unittest.TestCase):
    def test_expected_classes(self):
        cases = {
            "token_embd.weight": TensorClass.Resident,
            "output.weight": TensorClass.Resident,
            "output_hc_up.weight": TensorClass.Resident,
            "blk.0.ffn_gate_shexp.weight": TensorClass.Resident,
            "blk.0.ffn_gate_inp.weight": TensorClass.Resident,
            "blk.0.hc_attn_norm.weight": TensorClass.Resident,
            "blk.0.attn_q.weight": TensorClass.Resident,
            "blk.1.ple_key.weight": TensorClass.Resident,
            "blk.0.rope_freqs.weight": TensorClass.Rope,
            "blk.0.ffn_gate_exps.weight": TensorClass.Expert,
            "blk.1.ffn_up_exps.weight": TensorClass.Expert,
            "blk.0.ffn_down_experts.weight": TensorClass.Expert,
            "blk.2.ffn_gate_exps.weight": TensorClass.Mtp,
            "blk.2.nextn.eh_proj.weight": TensorClass.Mtp,
            "blk.2.attn_q.weight": TensorClass.Mtp,
            "per_layer_token_embd.weight": TensorClass.Ple,
            "mystery_tensor.weight": TensorClass.Other,
            "blk.9.attn_q.weight": TensorClass.Other,
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertIs(classify_tensor(name, block_count=3, nextn_predict_layers=1), expected)

    def test_parse_layer(self):
        self.assertEqual(parse_layer("blk.12.attn_q.weight"), 12)
        self.assertIsNone(parse_layer("token_embd.weight"))


class TestPlan(TinyBundleMixin, unittest.TestCase):
    def test_plan_sizes_and_offsets(self):
        plan = build_plan(self.shards)
        self.assertEqual(plan.class_counts["Expert"], 6)
        self.assertEqual(plan.class_counts["Mtp"], 4)
        self.assertEqual(plan.class_counts["Ple"], 1)
        self.assertEqual(plan.class_counts["Rope"], 1)
        self.assertEqual(plan.class_counts["Resident"], 6)
        self.assertEqual(plan.class_counts["Other"], 0)
        self.assertEqual(len(plan.experts), 8)
        self.assertEqual(plan.experts_per_layer, 4)
        self.assertEqual(plan.trunk_layers, 2)

        # Core file: source order minus experts/ple, each 4 KiB aligned.
        core_specs = [s for s in self.specs1 if classify_tensor(
            s.name, block_count=3, nextn_predict_layers=1) not in (TensorClass.Expert,)]
        cursor = 0
        expected_offsets = {}
        for spec in core_specs:
            expected_offsets[spec.name] = align(cursor)
            cursor = expected_offsets[spec.name] + len(spec.payload)
        self.assertEqual(plan.files["core_resident.bin"], cursor)

        by_name = {t.name: t for t in plan.tensors}
        for name, offset in expected_offsets.items():
            self.assertEqual(by_name[name].offset, offset, name)
            self.assertEqual(offset % PAGE_SIZE, 0, name)

        # Experts: each slice is 2048 elems Q8_0 = 2176 B; a record is
        # 3 slices = 6528 B padded to 8192 B; 8 records = 65536 B.
        self.assertEqual(plan.files["experts_4k.bin"], 8 * 8192)
        for record in plan.experts:
            self.assertEqual(record.bytes, 8192)
            self.assertEqual(record.unpadded_bytes, 6528)
            self.assertEqual(record.quant_type, engine_quant_value("Q8_0"))
        self.assertEqual(plan.experts[1].offset, 8192)
        self.assertEqual(plan.experts[4].offset, 4 * 8192)
        self.assertEqual(plan.files["expert_index.bin"], 8 * RECORD_SIZE)

        # PLE: ceil(130/56) = 3 pages.
        self.assertEqual(plan.ple["rows"], 130)
        self.assertEqual(plan.ple["row_bytes"], 72)
        self.assertEqual(plan.ple["rows_per_page"], 56)
        self.assertEqual(plan.ple["pages"], 3)
        self.assertEqual(plan.files["engram_ple.bin"], 3 * PAGE_SIZE)

        # Stacked entry points at expert 0's slice.
        gate = by_name["blk.0.ffn_gate_exps.weight"]
        self.assertEqual(gate.offset, 0)
        self.assertEqual(gate.bytes, 2176)
        self.assertEqual(gate.stacked_experts, 4)
        self.assertEqual(gate.slice_offset_in_record, 0)
        up = by_name["blk.0.ffn_up_exps.weight"]
        # Expert 0's record starts at 0, so its up slice is at 2176
        # (aligned relative to the record start, not the file).
        self.assertEqual(up.offset, 2176)

    def test_stacked_entry_relative_offset(self):
        plan = build_plan(self.shards)
        by_name = {t.name: t for t in plan.tensors}
        # slice_offset_in_record: gate 0, up 2176, down 4352.
        self.assertEqual(by_name["blk.0.ffn_up_exps.weight"].slice_offset_in_record, 2176)
        self.assertEqual(by_name["blk.0.ffn_down_exps.weight"].slice_offset_in_record, 4352)
        self.assertEqual(by_name["blk.1.ffn_gate_exps.weight"].offset, 4 * 8192)


class TestPleOffsets(unittest.TestCase):
    def test_row_offsets(self):
        self.assertEqual(ple_row_offset(0), 0)
        self.assertEqual(ple_row_offset(55), 55 * 72)
        self.assertEqual(ple_row_offset(56), 4096)
        self.assertEqual(ple_row_offset(129), 2 * 4096 + 17 * 72)

    def test_record_format_size(self):
        self.assertEqual(struct.calcsize(RECORD_FORMAT), 24)
        self.assertEqual(RECORD_SIZE, 24)


class TestPackRoundTrip(TinyBundleMixin, unittest.TestCase):
    def test_pack_verify_and_contents(self):
        manifest = pack(self.shards, self.out)
        verified = verify(self.out)
        self.assertEqual(verified.to_dict(), manifest.to_dict())

        by_name = {s.name: s for s in self.specs1 + self.specs2}
        core = (self.out / "core_resident.bin").read_bytes()
        mani = manifest.to_dict()
        for entry in mani["tensors"]:
            if entry["class"] in ("Expert", "Ple"):
                continue
            payload = by_name[entry["name"]].payload
            self.assertEqual(len(payload), entry["bytes"], entry["name"])
            self.assertEqual(core[entry["offset"]:entry["offset"] + len(payload)], payload, entry["name"])
            # Padding after the payload up to the next tensor is zero.
            end = entry["offset"] + len(payload)
            nxt = align(end)
            if nxt <= len(core):
                self.assertEqual(core[end:nxt], b"\x00" * (nxt - end), entry["name"])

        experts_data = (self.out / "experts_4k.bin").read_bytes()
        specs_by_name = by_name
        for entry in mani["experts"]:
            off = entry["offset"]
            layer = entry["layer"]
            for role, slice_off, nbytes in (
                ("gate", 0, entry["gate_bytes"]),
                ("up", entry["gate_bytes"], entry["up_bytes"]),
                ("down", entry["gate_bytes"] + entry["up_bytes"], entry["down_bytes"]),
            ):
                suffix = {"gate": "ffn_gate_exps", "up": "ffn_up_exps", "down": "ffn_down_exps"}[role]
                payload = specs_by_name[f"blk.{layer}.{suffix}.weight"].payload
                start = entry["expert"] * nbytes
                self.assertEqual(
                    experts_data[off + slice_off: off + slice_off + nbytes],
                    payload[start:start + nbytes],
                    f"layer {layer} expert {entry['expert']} {role}",
                )
            # Record padding is zero.
            pad_start = off + entry["unpadded_bytes"]
            self.assertEqual(experts_data[pad_start:off + entry["bytes"]],
                             b"\x00" * (entry["bytes"] - entry["unpadded_bytes"]))

        # PLE rows land at page-packed offsets, page tails are zero.
        ple_data = (self.out / "engram_ple.bin").read_bytes()
        self.assertEqual(len(ple_data), 3 * PAGE_SIZE)
        source = by_name["per_layer_token_embd.weight"].payload
        for row in (0, 55, 56, 112, 129):
            off = ple_row_offset(row)
            self.assertEqual(ple_data[off:off + 72], source[row * 72:(row + 1) * 72], f"row {row}")
        # Last page holds rows 112..129 (18 rows); tail is zero.
        tail_start = ple_row_offset(130 - 1) + 72
        self.assertEqual(ple_data[tail_start:], b"\x00" * (len(ple_data) - tail_start))

    def test_manifest_round_trip(self):
        manifest = pack(self.shards, self.out)
        target = self.dir / "elsewhere" / "manifest.json"
        returned = write_manifest(manifest, target)
        self.assertEqual(returned, target)
        again = read_manifest(target)
        self.assertEqual(again.to_dict(), manifest.to_dict())
        # Also readable from the bundle directory.
        self.assertEqual(read_manifest(self.out).to_dict(), manifest.to_dict())

    def test_expert_index_decodes_to_manifest(self):
        manifest = pack(self.shards, self.out)
        raw = (self.out / "expert_index.bin").read_bytes()
        self.assertEqual(len(raw), len(manifest.experts) * RECORD_SIZE)
        for i, entry in enumerate(manifest.experts):
            record = unpack_record(raw[i * RECORD_SIZE:(i + 1) * RECORD_SIZE])
            self.assertEqual(record.offset, entry["offset"])
            self.assertEqual(record.bytes, entry["bytes"])
            self.assertEqual(record.quant_type, engine_quant_value(entry["gate_quant"]))
            self.assertEqual(record.flags, entry["flags"])
            self.assertEqual(record.layer, entry["layer"])
            self.assertEqual(record.expert, entry["expert"])
            self.assertEqual(record.reserved, 0)

    def test_manifest_schema_fields(self):
        manifest = pack(self.shards, self.out).to_dict()
        self.assertEqual(manifest["version"], 1)
        self.assertEqual(manifest["page_size"], 4096)
        self.assertEqual(set(manifest["files"]), {
            "core_resident.bin", "experts_4k.bin", "expert_index.bin", "engram_ple.bin"})
        self.assertEqual(manifest["expert_record"]["size"], 24)
        self.assertEqual(manifest["expert_record"]["format"], RECORD_FORMAT)
        self.assertEqual(manifest["architecture"]["block_count"], 3)
        self.assertEqual(manifest["architecture"]["expert_count"], 4)
        self.assertEqual(manifest["totals"]["tensor_count"], len(manifest["tensors"]))
        self.assertEqual(manifest["totals"]["bytes_by_file"]["expert_index.bin"], 8 * 24)


class TestCorruption(TinyBundleMixin, unittest.TestCase):
    def _edit_manifest(self, mutate):
        path = self.out / "manifest.json"
        data = json.loads(path.read_text())
        mutate(data)
        path.write_text(json.dumps(data, indent=2) + "\n")

    def test_truncated_file_rejected(self):
        pack(self.shards, self.out)
        experts_path = self.out / "experts_4k.bin"
        with open(experts_path, "r+b") as f:
            f.truncate(experts_path.stat().st_size - 1)
        with self.assertRaises(PackError):
            verify(self.out)

    def test_flipped_alignment_rejected(self):
        pack(self.shards, self.out)

        def mutate(data):
            data["tensors"][0]["offset"] += 1

        self._edit_manifest(mutate)
        with self.assertRaises(PackError) as ctx:
            verify(self.out)
        self.assertIn("aligned", str(ctx.exception))

    def test_swapped_expert_order_rejected(self):
        pack(self.shards, self.out)

        def mutate(data):
            data["experts"][0], data["experts"][1] = data["experts"][1], data["experts"][0]

        self._edit_manifest(mutate)
        with self.assertRaises(PackError):
            verify(self.out)

    def test_bad_version_rejected(self):
        pack(self.shards, self.out)
        self._edit_manifest(lambda d: d.__setitem__("version", 99))
        with self.assertRaises(PackError):
            verify(self.out)


class TestRejections(TinyBundleMixin, unittest.TestCase):
    def test_unknown_quant_rejected(self):
        specs = [Spec("token_embd.weight", (32, 16), "Q8_0")]
        bad = self.dir / "bad.gguf"
        # Patch the writer output: rewrite with an unknown quant id by
        # building specs then corrupting the quant field is fiddly, so
        # write a header-only file with quant id 999 instead.
        out = bytearray()
        out += b"GGUF" + struct.pack("<I", 3)
        out += struct.pack("<Q", 1) + struct.pack("<Q", len(tiny_metadata(0)))
        for key, type_id, value in tiny_metadata(0):
            out += pack_string(key) + pack_value(type_id, value)
        out += pack_string("token_embd.weight")
        out += struct.pack("<I", 2) + struct.pack("<QQ", 32, 16)
        out += struct.pack("<I", 999) + struct.pack("<Q", 0)
        out += b"\x00" * ((-len(out)) % 8)
        bad.write_bytes(bytes(out))
        with self.assertRaises(GGUFError):
            pack([str(bad)], self.dir / "badbundle")

    def test_duplicate_name_rejected(self):
        dup1 = [Spec("token_embd.weight", (32, 16), "Q8_0"),
                Spec("token_embd.weight", (32, 16), "Q8_0")]
        path = self.dir / "dup.gguf"
        write_gguf(path, tiny_metadata(0), dup1)
        with self.assertRaises(GGUFError):
            pack([str(path)], self.dir / "dupbundle")

    def test_unrepresentable_expert_quant_rejected(self):
        # F32 has no engine enum value: packing stacked F32 experts
        # must fail loudly at plan time.
        specs = [
            Spec("token_embd.weight", (32, 16), "Q8_0"),
            Spec("blk.0.ffn_gate_exps.weight", (32, 64, 4), "F32"),
            Spec("blk.0.ffn_up_exps.weight", (32, 64, 4), "F32"),
            Spec("blk.0.ffn_down_exps.weight", (64, 32, 4), "F32"),
            Spec("blk.1.ffn_gate_exps.weight", (32, 64, 4), "Q8_0"),
            Spec("blk.1.ffn_up_exps.weight", (32, 64, 4), "Q8_0"),
            Spec("blk.1.ffn_down_exps.weight", (64, 32, 4), "Q8_0"),
            Spec("blk.2.ffn_gate_exps.weight", (32, 64, 4), "Q8_0"),
            Spec("blk.2.ffn_up_exps.weight", (32, 64, 4), "Q8_0"),
            Spec("blk.2.ffn_down_exps.weight", (64, 32, 4), "Q8_0"),
        ]
        path = self.dir / "f32exp.gguf"
        meta = [m for m in tiny_metadata(0) if m[0] != "split.count"]
        meta.append(("split.count", UINT16, 1))
        meta = [(k, t, (0 if k == "split.no" else v)) for k, t, v in meta]
        write_gguf(path, meta, specs)
        with self.assertRaises(PackError):
            build_plan([str(path)])


class TestCli(TinyBundleMixin, unittest.TestCase):
    def test_cli_pack_and_verify(self):
        from tools.q4m.cli import main

        self.assertEqual(main(["pack", *self.shards, "--out", str(self.out)]), 0)
        self.assertEqual(main(["verify", str(self.out)]), 0)
        self.assertEqual(main(["verify", str(self.dir / "nonexistent")]), 1)


if __name__ == "__main__":
    unittest.main()
