"""Pack GGUF shards into a bundle directory, and verify bundles.

Packing is streaming: payloads are copied in chunks of at most
8 MiB, seeking in each source shard to ``TensorInfo.file_offset``
(plus the per-expert slice offset for routed experts).  Whole
tensors are never loaded into memory.  Padding between aligned
offsets is produced by seeking the destination forward and finally
truncating each output file to its planned size, so padding regions
are sparse holes that read back as zeros; this is faster than
writing explicit zero chunks on real shards and the bytes observed
by any reader are identical.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from .gguf_reader import read_all
from .layout import (
    BUNDLE_FILES,
    CORE_RESIDENT_FILE,
    EXPERTS_FILE,
    EXPERT_INDEX_FILE,
    PAGE_SIZE,
    PLE_FILE,
    RECORD_SIZE,
    PackError,
    PackPlan,
    TensorClass,
    align_up,
    build_plan,
    engine_quant_value,
    expert_role,
    ple_row_offset,
    unpack_record,
)
from .manifest import BundleManifest, manifest_from_plan, read_manifest, write_manifest
from .quant_types import quant_block_size

__all__ = ["PackError", "pack", "verify", "CHUNK_BYTES"]

CHUNK_BYTES = 8 * 1024 * 1024


class _ShardReader:
    """Lazily opened source shards with chunked slice copies."""

    def __init__(self) -> None:
        self._handles: dict[str, Any] = {}

    def handle(self, path: str):
        if path not in self._handles:
            self._handles[path] = open(path, "rb")
        return self._handles[path]

    def copy(self, src_path: str, src_offset: int, dst, nbytes: int, what: str) -> None:
        src = self.handle(src_path)
        src.seek(src_offset)
        remaining = nbytes
        while remaining > 0:
            chunk = src.read(min(CHUNK_BYTES, remaining))
            if not chunk:
                raise PackError(
                    f"unexpected end of {src_path} while copying {what}: "
                    f"{remaining} bytes remain at source offset {src_offset + (nbytes - remaining)}"
                )
            dst.write(chunk)
            remaining -= len(chunk)

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()


def pack(shard_paths, out_dir) -> BundleManifest:
    """Pack ``shard_paths`` into ``out_dir`` and return its manifest.

    The layout is planned first (no payloads copied), then payloads
    are streamed per the plan, then ``manifest.json`` is written.
    """
    if isinstance(shard_paths, (str, bytes)) or hasattr(shard_paths, "__fspath__"):
        shard_paths = [shard_paths]
    shard_paths = list(shard_paths)
    if not shard_paths:
        raise PackError("pack: no shard paths given")
    out = Path(os.fspath(out_dir))
    out.mkdir(parents=True, exist_ok=True)

    shard_set = read_all(shard_paths)
    plan = build_plan(shard_set)
    reader = _ShardReader()
    try:
        _pack_core(plan, out, reader)
        _pack_experts(plan, out, reader)
        _pack_index(plan, out)
        _pack_ple(plan, out, reader)
    finally:
        reader.close()

    manifest = manifest_from_plan(plan)
    write_manifest(manifest, out)
    return manifest


def _open_out(out: Path, name: str):
    return open(out / name, "w+b")


def _pack_core(plan: PackPlan, out: Path, reader: _ShardReader) -> None:
    path = out / CORE_RESIDENT_FILE
    with _open_out(out, CORE_RESIDENT_FILE) as dst:
        for entry in plan.tensors:
            if entry.file != CORE_RESIDENT_FILE:
                continue
            assert entry.source is not None
            dst.seek(entry.offset)
            reader.copy(
                entry.source.shard_path,
                entry.source.file_offset,
                dst,
                entry.bytes,
                entry.name,
            )
        dst.truncate(plan.files[CORE_RESIDENT_FILE])


def _pack_experts(plan: PackPlan, out: Path, reader: _ShardReader) -> None:
    # Map (layer, role) -> (TensorInfo, slice_bytes)
    by_layer_role: dict[tuple[int, str], Any] = {}
    for entry in plan.tensors:
        if entry.tensor_class is TensorClass.Expert:
            role = expert_role(entry.name)
            assert role is not None and entry.layer is not None and entry.source is not None
            by_layer_role[(entry.layer, role)] = entry

    with _open_out(out, EXPERTS_FILE) as dst:
        for record in plan.experts:
            dst.seek(record.offset)
            for role in ("gate", "up", "down"):
                entry = by_layer_role[(record.layer, role)]
                slice_bytes = {
                    "gate": record.gate_bytes,
                    "up": record.up_bytes,
                    "down": record.down_bytes,
                }[role]
                if slice_bytes != entry.slice_bytes:
                    raise PackError(
                        f"internal slice size mismatch for {entry.name} expert {record.expert}"
                    )
                src_offset = entry.source.file_offset + record.expert * slice_bytes
                reader.copy(
                    entry.source.shard_path,
                    src_offset,
                    dst,
                    slice_bytes,
                    f"{entry.name} expert {record.expert}",
                )
        dst.truncate(plan.files[EXPERTS_FILE])


def _pack_index(plan: PackPlan, out: Path) -> None:
    with _open_out(out, EXPERT_INDEX_FILE) as dst:
        for record in plan.experts:
            dst.write(record.to_bytes())
        dst.truncate(plan.files[EXPERT_INDEX_FILE])


def _pack_ple(plan: PackPlan, out: Path, reader: _ShardReader) -> None:
    with _open_out(out, PLE_FILE) as dst:
        if plan.ple.get("rows"):
            entry = next(e for e in plan.tensors if e.tensor_class is TensorClass.Ple)
            assert entry.source is not None
            rows = int(plan.ple["rows"])
            row_bytes = int(plan.ple["row_bytes"])
            rows_per_page = int(plan.ple["rows_per_page"])
            for page_start in range(0, rows, rows_per_page):
                page_rows = min(rows_per_page, rows - page_start)
                dst.seek(ple_row_offset(page_start))
                reader.copy(
                    entry.source.shard_path,
                    entry.source.file_offset + page_start * row_bytes,
                    dst,
                    page_rows * row_bytes,
                    f"PLE rows {page_start}..{page_start + page_rows - 1}",
                )
        dst.truncate(plan.files[PLE_FILE])


# --- Verification -------------------------------------------------------


def _fail(msg: str):
    raise PackError(msg)


def verify(bundle_dir) -> BundleManifest:
    """Re-read a bundle's manifest and files and check every invariant.

    Checks: manifest version/page size, exact file sizes, 4 KiB
    alignment of every tensor and expert offset, expert ordering
    (layer-major, ascending contiguous offsets), that
    ``expert_index.bin`` decodes to exactly the manifest ``experts``
    list, tensor bounds and non-overlap inside each file (stacked
    expert entries are checked against expert 0's record instead),
    class/file totals, and PLE geometry.  Raises :class:`PackError`
    with a specific message on the first violation found.
    """
    bundle = Path(os.fspath(bundle_dir))
    manifest = read_manifest(bundle)
    data = manifest.to_dict()

    if data["version"] != 1:
        _fail(f"unsupported manifest version {data['version']!r}, expected 1")
    if data["page_size"] != PAGE_SIZE:
        _fail(f"unsupported page_size {data['page_size']!r}, expected {PAGE_SIZE}")

    files = data["files"]
    if set(files) != set(BUNDLE_FILES):
        _fail(f"manifest files must be exactly {sorted(BUNDLE_FILES)}, got {sorted(files)}")
    sizes: dict[str, int] = {}
    for name in BUNDLE_FILES:
        entry = files[name]
        if not isinstance(entry, dict) or not isinstance(entry.get("bytes"), int):
            _fail(f"manifest files[{name!r}] must have an integer bytes field")
        actual_path = bundle / name
        if not actual_path.is_file():
            _fail(f"bundle file {name} is missing")
        actual = actual_path.stat().st_size
        if actual != entry["bytes"]:
            _fail(
                f"file size mismatch for {name}: manifest says {entry['bytes']}, "
                f"file is {actual} bytes"
            )
        sizes[name] = actual

    if sizes[EXPERT_INDEX_FILE] != len(data["experts"]) * RECORD_SIZE:
        _fail(
            f"expert_index.bin is {sizes[EXPERT_INDEX_FILE]} bytes but "
            f"{len(data['experts'])} experts need {len(data['experts']) * RECORD_SIZE} bytes"
        )

    _verify_expert_record_section(data)
    _verify_tensors(data, sizes)
    _verify_experts(data, sizes, bundle)
    _verify_ple(data, sizes)
    _verify_totals(data, sizes)

    return manifest


def _verify_expert_record_section(data: Mapping[str, Any]) -> None:
    section = data["expert_record"]
    if not isinstance(section, dict):
        _fail("manifest expert_record must be an object")
    if section.get("size") != RECORD_SIZE:
        _fail(f"expert_record.size must be {RECORD_SIZE}, got {section.get('size')!r}")
    if section.get("format") != "<QIHHHHI":
        _fail(f"expert_record.format must be '<QIHHHHI', got {section.get('format')!r}")
    if section.get("quant_by_name") != _expected_quant_by_name():
        _fail("expert_record.quant_by_name does not match the engine quant enum table")


def _expected_quant_by_name() -> dict[str, int]:
    from .layout import ENGINE_QUANT_BY_NAME

    return dict(ENGINE_QUANT_BY_NAME)


def _verify_tensors(data: Mapping[str, Any], sizes: Mapping[str, int]) -> None:
    tensors = data["tensors"]
    if not isinstance(tensors, list):
        _fail("manifest tensors must be a list")
    seen_names = set()
    intervals: dict[str, list[tuple[int, int, str]]] = {name: [] for name in BUNDLE_FILES}
    expert0_records = {}
    for expert in data["experts"]:
        if isinstance(expert, dict) and expert.get("expert") == 0:
            expert0_records[expert.get("layer")] = expert

    for entry in tensors:
        if not isinstance(entry, dict):
            _fail("manifest tensor entries must be objects")
        name = entry.get("name")
        for key in ("name", "class", "quant", "shape", "file", "offset", "bytes", "layer"):
            if key not in entry:
                _fail(f"tensor entry {name!r} is missing {key!r}")
        if name in seen_names:
            _fail(f"duplicate tensor entry {name!r} in manifest")
        seen_names.add(name)
        cls = entry["class"]
        if cls not in {c.value for c in TensorClass}:
            _fail(f"tensor {name!r} has unknown class {cls!r}")
        fname = entry["file"]
        if fname not in BUNDLE_FILES:
            _fail(f"tensor {name!r} references unknown file {fname!r}")
        offset, nbytes = entry["offset"], entry["bytes"]
        if not isinstance(offset, int) or not isinstance(nbytes, int) or offset < 0 or nbytes < 0:
            _fail(f"tensor {name!r} has invalid offset/bytes {offset!r}/{nbytes!r}")
        # Whole-tensor offsets are 4 KiB aligned.  A stacked expert
        # entry points inside expert 0's record at its slice offset,
        # which is aligned only relative to that record (record start
        # plus slice_offset_in_record), so it is exempt here and
        # checked by _verify_stacked_entry instead.
        if cls != "Expert" and offset % PAGE_SIZE != 0:
            _fail(
                f"tensor {name!r} offset {offset} in {fname} is not "
                f"{PAGE_SIZE}-byte aligned"
            )
        if offset + nbytes > sizes[fname]:
            _fail(
                f"tensor {name!r} spans [{offset}, {offset + nbytes}) which "
                f"exceeds {fname} size {sizes[fname]}"
            )
        if cls == "Expert":
            _verify_stacked_entry(entry, expert0_records)
        else:
            intervals[fname].append((offset, offset + nbytes, name))

    for fname, spans in intervals.items():
        spans.sort()
        for (s0, e0, n0), (s1, e1, n1) in zip(spans, spans[1:]):
            if s1 < e0:
                _fail(
                    f"tensors {n0!r} and {n1!r} overlap in {fname}: "
                    f"[{s0}, {e0}) vs [{s1}, {e1})"
                )


def _verify_stacked_entry(entry: Mapping[str, Any], expert0_records: Mapping[Any, Any]) -> None:
    name = entry["name"]
    for key in ("stacked_experts", "slice_bytes", "slice_offset_in_record"):
        if key not in entry:
            _fail(f"stacked expert tensor {name!r} is missing {key!r}")
    if entry["bytes"] != entry["slice_bytes"]:
        _fail(
            f"stacked expert tensor {name!r} bytes {entry['bytes']} != "
            f"slice_bytes {entry['slice_bytes']}"
        )
    record = expert0_records.get(entry["layer"])
    if record is None:
        _fail(f"stacked expert tensor {name!r} layer {entry['layer']} has no expert 0 record")
    expected = record["offset"] + entry["slice_offset_in_record"]
    if entry["offset"] != expected:
        _fail(
            f"stacked expert tensor {name!r} offset {entry['offset']} does not "
            f"point at expert 0's slice (expected {expected})"
        )
    if record["offset"] + record["bytes"] < entry["offset"] + entry["bytes"]:
        _fail(f"stacked expert tensor {name!r} slice escapes expert 0's record")


def _verify_experts(data: Mapping[str, Any], sizes: Mapping[str, int], bundle: Path) -> None:
    experts = data["experts"]
    if not isinstance(experts, list):
        _fail("manifest experts must be a list")
    index_path = bundle / EXPERT_INDEX_FILE
    try:
        index_bytes = index_path.read_bytes()
    except OSError as exc:
        raise PackError(f"cannot read {EXPERT_INDEX_FILE}: {exc}") from exc

    prev_key = None
    cursor = 0
    experts_per_layer: int | None = None
    by_layer: dict[int, list[Mapping[str, Any]]] = {}
    for pos, entry in enumerate(experts):
        if not isinstance(entry, dict):
            _fail(f"expert entry {pos} must be an object")
        for key in (
            "layer", "expert", "global_id", "offset", "bytes", "quant", "flags",
            "gate_quant", "up_quant", "down_quant",
            "gate_bytes", "up_bytes", "down_bytes", "unpadded_bytes",
        ):
            if key not in entry:
                _fail(f"expert entry {pos} is missing {key!r}")
        layer, expert_idx = entry["layer"], entry["expert"]
        if not isinstance(layer, int) or not isinstance(expert_idx, int):
            _fail(f"expert entry {pos} layer/expert must be ints")
        key = (layer, expert_idx)
        if prev_key is not None and key <= prev_key:
            _fail(
                f"experts are not sorted layer-major ascending at position {pos}: "
                f"{key} follows {prev_key}"
            )
        prev_key = key
        by_layer.setdefault(layer, []).append(entry)

        if entry["offset"] % PAGE_SIZE != 0:
            _fail(f"expert {key} offset {entry['offset']} is not {PAGE_SIZE}-byte aligned")
        if entry["offset"] != cursor:
            _fail(
                f"expert {key} offset {entry['offset']} is not the cumulative "
                f"padded offset {cursor} (unsorted, gapped, or overlapping records)"
            )
        if entry["bytes"] % PAGE_SIZE != 0 or entry["bytes"] == 0:
            _fail(f"expert {key} padded bytes {entry['bytes']} is not a positive {PAGE_SIZE} multiple")
        if entry["offset"] + entry["bytes"] > sizes[EXPERTS_FILE]:
            _fail(f"expert {key} record exceeds {EXPERTS_FILE} size {sizes[EXPERTS_FILE]}")
        unpadded = entry["gate_bytes"] + entry["up_bytes"] + entry["down_bytes"]
        if entry["unpadded_bytes"] != unpadded:
            _fail(
                f"expert {key} unpadded_bytes {entry['unpadded_bytes']} != "
                f"gate+up+down slice bytes {unpadded}"
            )
        if align_up(unpadded) != entry["bytes"]:
            _fail(
                f"expert {key} bytes {entry['bytes']} is not the {PAGE_SIZE}-aligned "
                f"padded length of {unpadded} unpadded bytes"
            )
        if entry["quant"] != entry["gate_quant"]:
            _fail(f"expert {key} quant {entry['quant']!r} != gate_quant {entry['gate_quant']!r}")
        if entry["flags"] != 0:
            _fail(f"expert {key} flags must be 0 for routed trunk experts, got {entry['flags']}")
        cursor += entry["bytes"]

        raw = index_bytes[pos * RECORD_SIZE:(pos + 1) * RECORD_SIZE]
        record = unpack_record(raw)
        expected_quant = engine_quant_value(entry["gate_quant"])
        if (
            record.offset != entry["offset"]
            or record.bytes != entry["bytes"]
            or record.quant_type != expected_quant
            or record.flags != entry["flags"]
            or record.layer != layer
            or record.expert != expert_idx
            or record.reserved != 0
        ):
            _fail(
                f"expert_index.bin record {pos} (layer {layer}, expert {expert_idx}) "
                f"does not decode to the manifest expert entry: "
                f"index=({record.offset}, {record.bytes}, quant={record.quant_type}, "
                f"flags={record.flags}, layer={record.layer}, expert={record.expert}, "
                f"reserved={record.reserved}) manifest offset={entry['offset']} "
                f"bytes={entry['bytes']} quant_type={expected_quant}"
            )

    if experts:
        counts = {len(v) for v in by_layer.values()}
        if len(counts) != 1:
            _fail(f"expert counts per layer differ: {sorted(counts)}")
        experts_per_layer = counts.pop()
        layers = sorted(by_layer)
        if layers != list(range(min(layers), max(layers) + 1)):
            _fail(f"expert layers are not contiguous: {layers}")
        # global_id must be layer*experts_per_layer+expert with
        # layers numbered from 0 in a well-formed bundle.
        for entry in experts:
            expected_gid = entry["layer"] * (experts_per_layer or 0) + entry["expert"]
            if entry["global_id"] != expected_gid:
                _fail(
                    f"expert ({entry['layer']}, {entry['expert']}) global_id "
                    f"{entry['global_id']} != layer*experts_per_layer+expert {expected_gid}"
                )
            if entry["expert"] >= (experts_per_layer or 0):
                _fail(f"expert index {entry['expert']} out of range for layer ({entry['layer']})")

    if cursor != sizes[EXPERTS_FILE]:
        _fail(
            f"expert records end at {cursor} but {EXPERTS_FILE} is {sizes[EXPERTS_FILE]} bytes"
        )


def _verify_ple(data: Mapping[str, Any], sizes: Mapping[str, int]) -> None:
    ple = data["ple"]
    if not isinstance(ple, dict):
        _fail("manifest ple must be an object")
    for key in ("rows", "row_bytes", "rows_per_page", "pages", "bytes"):
        if key not in ple:
            _fail(f"manifest ple is missing {key!r}")
    rows, row_bytes = ple["rows"], ple["row_bytes"]
    rows_per_page, pages = ple["rows_per_page"], ple["pages"]
    if rows_per_page != PAGE_SIZE // 72 or rows_per_page != 56:
        _fail(f"ple.rows_per_page must be 56, got {rows_per_page!r}")
    if row_bytes != 72:
        _fail(f"ple.row_bytes must be 72, got {row_bytes!r}")
    expected_pages = (rows + rows_per_page - 1) // rows_per_page if rows else 0
    if pages != expected_pages:
        _fail(f"ple.pages is {pages}, expected ceil({rows}/56) = {expected_pages}")
    if ple["bytes"] != pages * PAGE_SIZE:
        _fail(f"ple.bytes is {ple['bytes']}, expected pages*4096 = {pages * PAGE_SIZE}")
    if ple["bytes"] != sizes[PLE_FILE]:
        _fail(f"ple.bytes {ple['bytes']} != {PLE_FILE} size {sizes[PLE_FILE]}")
    # The row stride must be derivable from the IQ4_NL block table.
    elems, nbytes = quant_block_size("IQ4_NL")
    if 128 // elems * nbytes != row_bytes:
        _fail("ple row_bytes is inconsistent with the IQ4_NL block size for 128-wide rows")
    if rows:
        name = ple.get("tensor")
        entries = [t for t in data["tensors"] if t.get("name") == name] if name else []
        if not entries:
            _fail(f"ple tensor {name!r} has no tensors[] entry")
        entry = entries[0]
        if entry["class"] != "Ple" or entry["file"] != PLE_FILE or entry["offset"] != 0:
            _fail(f"ple tensor entry {name!r} must be class Ple in {PLE_FILE} at offset 0")
        if entry["bytes"] != rows * row_bytes:
            _fail(
                f"ple tensor {name!r} bytes {entry['bytes']} != rows*row_bytes "
                f"{rows * row_bytes}"
            )
        if entry["quant"] != "IQ4_NL" or list(entry["shape"]) != [rows, 128]:
            _fail(f"ple tensor {name!r} must be IQ4_NL with shape [{rows}, 128]")


def _verify_totals(data: Mapping[str, Any], sizes: Mapping[str, int]) -> None:
    totals = data["totals"]
    if not isinstance(totals, dict):
        _fail("manifest totals must be an object")
    by_class = {cls.value: 0 for cls in TensorClass}
    for entry in data["tensors"]:
        logical = entry["bytes"]
        if entry["class"] == "Expert":
            logical = entry["bytes"] * entry["stacked_experts"]
        by_class[entry["class"]] += logical
    if totals.get("bytes_by_class") != by_class:
        _fail(
            f"totals.bytes_by_class {totals.get('bytes_by_class')} != "
            f"recomputed class totals {by_class}"
        )
    by_file = {name: sizes[name] for name in BUNDLE_FILES}
    if totals.get("bytes_by_file") != by_file:
        _fail(
            f"totals.bytes_by_file {totals.get('bytes_by_file')} != "
            f"actual file sizes {by_file}"
        )
    if totals.get("tensor_count") != len(data["tensors"]):
        _fail(
            f"totals.tensor_count {totals.get('tensor_count')} != "
            f"number of tensors[] entries {len(data['tensors'])}"
        )
