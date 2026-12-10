"""Tests for the GGUF header reader and tensor inventory."""

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

from tools.q4m.gguf_reader import (
    GGUFError,
    GGUFReader,
    inventory,
    read_all,
    read_shard,
)
from tools.q4m.inventory import inventory as inventory_from_module
from tools.q4m.quant_types import QUANT_TYPES, quant_block_size, quant_name

# Metadata value type ids.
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


def build_gguf(metadata, tensors, version=3, magic=b"GGUF", alignment=8, payload=b""):
    """Header + metadata + tensor table, padded to ``alignment``.

    ``metadata`` is a list of (key, type_id, value).  ``tensors`` is a
    list of (name, stored_dims, quant_id, relative_offset).
    """
    out = magic
    out += struct.pack("<I", version)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(metadata))
    for key, type_id, value in metadata:
        out += pack_string(key)
        out += pack_value(type_id, value)
    for name, dims, quant_id_value, rel_offset in tensors:
        out += pack_string(name)
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<I", quant_id_value)
        out += struct.pack("<Q", rel_offset)
    pad = (-len(out)) % alignment
    out += b"\x00" * pad
    out += payload
    return out


def valid_metadata(alignment=32):
    return [
        ("general.alignment", UINT32, alignment),
        ("general.name", STRING, "tiny-model"),
        ("general.architecture", STRING, "tinyarch"),
        ("tinyarch.block_count", UINT32, 3),
        ("tinyarch.attention.head_count", UINT32, 4),
        ("tinyarch.attention.head_count_kv", UINT32, 1),
        ("tinyarch.attention.key_length", UINT32, 16),
        ("tinyarch.expert_count", UINT32, 8),
        ("tinyarch.expert_used_count", UINT32, 2),
        ("tinyarch.attention.recurrent_layers", ARRAY, (BOOL, [True, False, True])),
        ("tinyarch.nextn_predict_layers", UINT32, 1),
        ("custom.float", FLOAT32, 1.5),
        ("custom.int32", INT32, -7),
        ("custom.uint64", UINT64, 1234567890123),
        ("custom.bool", BOOL, True),
        ("custom.float64", FLOAT64, 2.25),
        ("custom.int_array", ARRAY, (INT32, [1, 2, 3])),
        ("custom.str_array", ARRAY, (STRING, ["aa", "b"])),
        ("tokenizer.ggml.tokens", ARRAY, (STRING, ["x", "y", "z", "w"])),
        ("split.no", UINT16, 0),
        ("split.count", UINT16, 1),
    ]


def valid_tensors():
    return [
        ("token_embd.weight", (8, 16), QUANT_TYPES["Q8_0"], 0),
        ("blk.0.weight", (32,), QUANT_TYPES["F32"], 1024),
        ("blk.0.qweight", (256, 4), QUANT_TYPES["IQ4_NL"], 2048),
    ]


class TempFileMixin:
    def write_tmp(self, data):
        fd, name = tempfile.mkstemp(suffix=".gguf")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        self.addCleanup(os.unlink, name)
        return name


class TestValidParse(TempFileMixin, unittest.TestCase):
    def test_valid_parse(self):
        data = build_gguf(valid_metadata(32), valid_tensors(), alignment=32)
        path = self.write_tmp(data)
        meta = read_shard(path)

        self.assertEqual(meta.version, 3)
        self.assertEqual(meta.tensor_count, 3)
        self.assertEqual(meta.metadata_kv_count, len(valid_metadata(32)))
        self.assertEqual(meta.alignment, 32)
        self.assertEqual(meta["general.name"], "tiny-model")
        self.assertEqual(meta.get("custom.float"), 1.5)
        self.assertEqual(meta.get("custom.int32"), -7)
        self.assertEqual(meta.get("custom.uint64"), 1234567890123)
        self.assertEqual(meta.get("custom.bool"), True)
        self.assertEqual(meta.get("custom.float64"), 2.25)
        self.assertEqual(meta.get("custom.int_array"), [1, 2, 3])
        self.assertEqual(meta.get("custom.str_array"), ["aa", "b"])
        self.assertEqual(meta.get("missing", "fallback"), "fallback")

        # Alignment: data start is after the table, rounded up to 32.
        self.assertEqual(meta.data_offset % 32, 0)
        unpadded = 4 + 4 + 8 + 8
        for key, type_id, value in valid_metadata(32):
            unpadded += len(pack_string(key)) + len(pack_value(type_id, value))
        for name, dims, _qid, _off in valid_tensors():
            unpadded += len(pack_string(name)) + 4 + 8 * len(dims) + 4 + 8
        self.assertEqual(meta.data_offset, ((unpadded + 31) // 32) * 32)

        by_name = {t.name: t for t in meta.tensors}
        embd = by_name["token_embd.weight"]
        self.assertEqual(embd.quant, "Q8_0")
        self.assertEqual(embd.quant_id, QUANT_TYPES["Q8_0"])
        self.assertEqual(embd.dims, (8, 16))       # stored order
        self.assertEqual(embd.shape, (16, 8))      # reversed
        self.assertEqual(embd.n_elements, 128)
        self.assertEqual(embd.byte_size, 128 // 32 * 34)
        self.assertEqual(embd.file_offset, meta.data_offset + 0)

        w = by_name["blk.0.weight"]
        self.assertEqual(w.quant, "F32")
        self.assertEqual(w.shape, (32,))
        self.assertEqual(w.n_elements, 32)
        self.assertEqual(w.byte_size, 32 * 4)
        self.assertEqual(w.file_offset, meta.data_offset + 1024)

        q = by_name["blk.0.qweight"]
        self.assertEqual(q.quant, "IQ4_NL")
        self.assertEqual(q.shape, (4, 256))
        self.assertEqual(q.n_elements, 1024)
        self.assertEqual(q.byte_size, 1024 // 32 * 18)
        self.assertEqual(q.file_offset, meta.data_offset + 2048)

        # GGUFReader wrapper exposes the same parse.
        reader = GGUFReader(path)
        self.assertEqual(reader.version, 3)
        self.assertEqual(reader.data_offset, meta.data_offset)
        self.assertEqual([t.name for t in reader.tensors], [t.name for t in meta.tensors])

    def test_default_alignment_is_8(self):
        metadata = [("general.name", STRING, "x")]
        data = build_gguf(metadata, valid_tensors(), alignment=8)
        meta = read_shard(self.write_tmp(data))
        self.assertEqual(meta.alignment, 8)
        self.assertEqual(meta.data_offset % 8, 0)


class TestRejections(TempFileMixin, unittest.TestCase):
    def test_bad_magic_rejected(self):
        data = build_gguf(valid_metadata(), valid_tensors(), magic=b"XXXX")
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(data))

    def test_byte_reversed_magic_rejected(self):
        data = build_gguf(valid_metadata(), valid_tensors(), magic=b"FUGG")
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(data))

    def test_unsupported_versions_rejected(self):
        for version in (1, 99):
            data = build_gguf(valid_metadata(), valid_tensors(), version=version)
            with self.assertRaises(GGUFError, msg=f"version {version}"):
                read_shard(self.write_tmp(data))

    def test_truncated_header_mid_string_rejected(self):
        data = build_gguf(valid_metadata(), valid_tensors())
        cut = data[:30]  # inside the first metadata key string
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(cut))

    def test_truncated_tensor_table_rejected(self):
        data = build_gguf(valid_metadata(), valid_tensors(), alignment=8)
        meta_len = len(data)
        cut = data[: meta_len - 20]  # last tensor entry is incomplete
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(cut))

    def test_declared_string_length_beyond_file_rejected(self):
        raw = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 1)
        raw += struct.pack("<Q", 10_000_000) + b"short"
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(raw))

    def test_huge_string_length_rejected(self):
        raw = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 1)
        raw += struct.pack("<Q", 2_000_000_000) + b"short"
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(raw))

    def test_unknown_metadata_value_type_rejected(self):
        raw = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 1)
        raw += pack_string("k") + struct.pack("<I", 99) + b"\x00" * 8
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(raw))

    def test_duplicate_tensor_name_rejected(self):
        tensors = [
            ("dup.weight", (32,), QUANT_TYPES["F32"], 0),
            ("dup.weight", (32,), QUANT_TYPES["F32"], 128),
        ]
        data = build_gguf(valid_metadata(), tensors)
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(data))

    def test_too_many_dims_rejected(self):
        tensors = [("big.weight", (2, 2, 2, 2, 2), QUANT_TYPES["F32"], 0)]
        data = build_gguf(valid_metadata(), tensors)
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(data))

    def test_unknown_quant_rejected(self):
        tensors = [("mystery.weight", (32,), 999, 0)]
        data = build_gguf(valid_metadata(), tensors)
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(data))

    def test_element_count_not_divisible_rejected(self):
        tensors = [("odd.weight", (33,), QUANT_TYPES["Q8_0"], 0)]
        data = build_gguf(valid_metadata(), tensors)
        with self.assertRaises(GGUFError):
            read_shard(self.write_tmp(data))

    def test_missing_file_rejected(self):
        with self.assertRaises(GGUFError):
            read_shard("/nonexistent/definitely-not-here.gguf")


class TestPayloadAbsence(TempFileMixin, unittest.TestCase):
    def test_header_only_file_inventories(self):
        # No payload bytes at all: offsets point far past EOF.
        tensors = [
            ("a.weight", (8, 16), QUANT_TYPES["Q8_0"], 10**9),
            ("b.weight", (32,), QUANT_TYPES["F32"], 10**9 + 128),
        ]
        data = build_gguf(valid_metadata(), tensors, alignment=8, payload=b"")
        path = self.write_tmp(data)
        self.assertLess(os.path.getsize(path), 10**6)
        meta = read_shard(path)
        self.assertEqual(meta.tensors[0].file_offset, meta.data_offset + 10**9)
        result = inventory([path])
        self.assertEqual(result["tensor_count_total"], 2)
        json.dumps(result)


class TestQuantTypes(unittest.TestCase):
    def test_anchor_table(self):
        expected = {
            "F32": (0, 1, 4),
            "F16": (1, 1, 2),
            "BF16": (30, 1, 2),
            "Q8_0": (8, 32, 34),
            "Q4_K": (12, 256, 144),
            "Q5_K": (13, 256, 176),
            "Q6_K": (14, 256, 210),
            "IQ2_XXS": (16, 256, 66),
            "IQ2_XS": (17, 256, 74),
            "IQ3_S": (21, 256, 110),
            "IQ4_XS": (23, 256, 136),
            "IQ4_NL": (20, 32, 18),
        }
        for name, (qid, elems, nbytes) in expected.items():
            self.assertEqual(QUANT_TYPES[name], qid, name)
            self.assertEqual(quant_name(qid), name)
            self.assertEqual(quant_block_size(name), (elems, nbytes))
            self.assertEqual(quant_block_size(qid), (elems, nbytes))

    def test_required_names_present(self):
        for name in ["F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1",
                     "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K",
                     "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ4_XS", "IQ4_NL"]:
            self.assertIn(name, QUANT_TYPES)

    def test_unknown_quant_lookups_rejected(self):
        with self.assertRaises(GGUFError):
            quant_name(999)
        with self.assertRaises(GGUFError):
            quant_block_size("NOPE")
        with self.assertRaises(GGUFError):
            quant_block_size(999)


class TestInventory(TempFileMixin, unittest.TestCase):
    def test_inventory_json_stable_and_complete(self):
        data = build_gguf(valid_metadata(32), valid_tensors(), alignment=32)
        path = self.write_tmp(data)
        first = inventory(read_all([path]))
        second = inventory([path])
        self.assertIs(inventory_from_module, inventory)
        dump1 = json.dumps(first, indent=2, sort_keys=True)
        dump2 = json.dumps(second, indent=2, sort_keys=True)
        self.assertEqual(dump1, dump2)

        self.assertEqual(first["tensor_count_total"], 3)
        self.assertEqual(len(first["shards"]), 1)
        shard = first["shards"][0]
        self.assertEqual(shard["tensor_count"], 3)
        self.assertEqual(shard["split_no"], 0)
        self.assertEqual(Path(shard["path"]).name, shard["path"])  # basename only
        self.assertEqual(shard["total_bytes"], first["total_bytes"])

        summary = first["metadata_summary"]
        self.assertEqual(summary["block_count"], 3)
        self.assertEqual(summary["expert_count"], 8)
        self.assertEqual(summary["active_experts"], 2)
        self.assertEqual(summary["q_heads"], 4)
        self.assertEqual(summary["kv_heads"], 1)
        self.assertEqual(summary["head_dim"], 16)
        self.assertEqual(summary["split_count"], 1)
        self.assertEqual(summary["vocab_size"], 4)
        # Trunk is block_count - nextn = 2 entries: [True, False].
        self.assertEqual(summary["deltanet_layers"], 1)
        self.assertEqual(summary["qsa_layers"], 1)

        for tensor in shard["tensors"]:
            self.assertEqual(
                set(tensor),
                {"name", "quant", "shape", "n_elements", "bytes", "file_offset", "shard_index"},
            )

    def test_no_huge_arrays_in_inventory(self):
        metadata = valid_metadata() + [
            ("tokenizer.ggml.merges", ARRAY, (STRING, [f"tok{i}" for i in range(5000)]))
        ]
        data = build_gguf(metadata, valid_tensors())
        path = self.write_tmp(data)
        result = inventory([path])
        dump = json.dumps(result, sort_keys=True)
        self.assertNotIn("tok4999", dump)
        self.assertNotIn("merges", dump)


class TestRealShards(unittest.TestCase):
    def test_real_shard_inventory(self):
        env = os.environ.get("M1ENGINE_GGUF_SHARDS", "")
        paths = [p for p in env.split(os.pathsep) if p]
        if not paths:
            self.skipTest("M1ENGINE_GGUF_SHARDS not set")
        # Pass shards in reverse order; split ordering must restore them.
        shard_set = read_all(list(reversed(paths)))
        result = inventory(shard_set)
        self.assertEqual(result["tensor_count_total"], 912)
        counts = [s["tensor_count"] for s in result["shards"]]
        self.assertEqual(counts, [911, 1])
        summary = result["metadata_summary"]
        self.assertEqual(summary["split_count"], 2)
        self.assertEqual(summary["block_count"], 41)
        self.assertEqual(summary["expert_count"], 256)
        self.assertEqual(summary["active_experts"], 8)
        self.assertEqual(summary["q_heads"], 16)
        self.assertEqual(summary["kv_heads"], 2)
        self.assertEqual(summary["head_dim"], 256)
        self.assertEqual(summary["qsa_layers"], 10)
        self.assertEqual(summary["deltanet_layers"], 30)
        self.assertEqual(summary["vocab_size"], 248320)


if __name__ == "__main__":
    unittest.main()
